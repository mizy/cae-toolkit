#pragma once

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using Tensor = torch::Tensor;
using Id = int64_t;
using Rows = std::vector<Id>;

// A read-only mapping. Offsets are checked before exposing caller-owned tensor
// views.
class Mapping {
  char *data_ = nullptr;
  size_t bytes_;

public:
  explicit Mapping(const fs::path &path) {
    int fd = open(path.c_str(), O_RDONLY);
    struct stat statbuf{};
    if (fd < 0)
      throw std::runtime_error("Cannot open " + path.string());
    if (fstat(fd, &statbuf) != 0 || statbuf.st_size < 0) {
      close(fd);
      throw std::runtime_error("Invalid input size for " + path.string());
    }
    bytes_ = statbuf.st_size;
    if (!bytes_) {
      close(fd);
      return;
    }
    data_ = static_cast<char *>(
        mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (data_ == MAP_FAILED)
      throw std::runtime_error("Cannot map " + path.string());
  }
  Mapping(const Mapping &) = delete;
  ~Mapping() {
    if (data_)
      munmap(data_, bytes_);
  }

  template <class T>
  const T *range(Id offset, Id elements, size_t header = 0) const {
    if (offset < 0 || elements < 0 || header > bytes_ ||
        uint64_t(offset) + uint64_t(elements) > (bytes_ - header) / sizeof(T))
      throw std::out_of_range("Input slice outside native archive");
    if (!elements) {
      static const T empty{};
      return &empty;
    }
    return reinterpret_cast<const T *>(data_ + header) + offset;
  }
};

inline Rows row_list(const Tensor &tensor) {
  auto t = tensor.contiguous();
  return Rows(t.data_ptr<Id>(), t.data_ptr<Id>() + t.numel());
}

enum class Draw { Nominal, Training, Validation };

class Dataset {
  torch::jit::Module meta_;
  std::map<std::string, std::unique_ptr<Mapping>> maps_;
  Tensor index_, row_geometry_;
  static Id bucket(Id n) { return ((n + 127) / 128) * 128; }

  template <class T>
  const T *read(const char *key, Id offset, Id n, size_t header = 0) const {
    return maps_.at(key)->range<T>(offset, n, header);
  }

public:
  Rows settings;
  Tensor scalars, labels, scale;
  explicit Dataset(const fs::path &root)
      : meta_(torch::jit::load((root / "dataset.pt").string(), torch::kCPU)) {
    auto get = [&](const char *k) {
      return meta_.attr(k).toTensor().contiguous();
    };
    settings = row_list(get("settings"));
    scalars = get("settings_f");
    labels = get("labels");
    scale = get("scale");
    index_ = get("index");
    row_geometry_ = get("row_geometry");
    TORCH_CHECK(settings.size() == 13 && index_.size(1) == 8 &&
                    settings[3] > 0 && settings[5] > 0,
                "Invalid native catalogue");
    for (auto name :
         {"coarse", "fine", "gather", "reverse", "parents", "nominal"})
      maps_[name] =
          std::make_unique<Mapping>(root / (std::string(name) + ".bin"));
    for (auto name : {"training", "validation"})
      maps_[name] =
          std::make_unique<Mapping>(root / (std::string(name) + ".npy"));
  }
  Tensor meta(const char *name) const { return meta_.attr(name).toTensor(); }
  Rows epoch_order(Id epoch) const {
    return row_list(meta("orders")[epoch - 1]);
  }
  Rows ids(const char *name) const { return row_list(meta(name)); }

  std::vector<torch::jit::IValue> pack(const Rows &real_rows, Draw draw,
                                       Id draw_index,
                                       torch::Device device) const {
    const Id batch = settings[3], ratio = settings[4],
             children = ratio * ratio * ratio, points = settings[5];
    TORCH_CHECK(!real_rows.empty() && Id(real_rows.size()) <= batch,
                "Invalid microbatch");
    Rows rows = real_rows;
    rows.resize(batch,
                rows.back()); // Padded rows never enter metrics or gradients.
    auto rid = torch::tensor(rows, torch::kLong);
    auto gids = row_geometry_.index_select(0, rid);
    auto indices = index_.index_select(0, gids);
    auto gi = indices.accessor<Id, 2>();
    Id coarse_count = 0, parents_count = 0, windows_count = 0;
    for (Id b = 0; b < batch; ++b) {
      coarse_count = std::max(coarse_count, gi[b][1]);
      parents_count += gi[b][3];
      windows_count += gi[b][5];
    }
    const Id nc = bucket(coarse_count),
             np = std::max<Id>(128, bucket(parents_count)),
             nw = std::max<Id>(128, bucket(windows_count));
    auto fl = torch::TensorOptions().dtype(torch::kFloat32);
    auto il = torch::TensorOptions().dtype(torch::kInt64);
    Tensor coarse = torch::zeros({batch, nc, 17}, fl),
           pad = torch::ones({batch, nc}, torch::kBool);
    Tensor fine = torch::zeros({np, children, 17}, fl),
           gather = torch::zeros({nw, children}, il);
    Tensor reverse = torch::zeros({np * children}, il),
           dest = torch::zeros({np}, il),
           active = torch::zeros({np}, torch::kBool);
    Tensor child_rows = torch::full({batch, nc}, -1, il),
           surface = torch::empty({batch, points, 6}, fl);
    Id p = 0, w = 0;
    for (Id b = 0; b < batch; ++b) {
      Id c0 = gi[b][0], cn = gi[b][1], p0 = gi[b][2], pn = gi[b][3],
         w0 = gi[b][4], wn = gi[b][5];
      std::copy_n(read<float>("coarse", c0 * 17, cn * 17), cn * 17,
                  coarse.data_ptr<float>() + b * nc * 17);
      std::fill_n(pad.data_ptr<bool>() + b * nc, cn, false);
      std::copy_n(read<float>("fine", p0 * children * 17, pn * children * 17),
                  pn * children * 17,
                  fine.data_ptr<float>() + p * children * 17);
      auto g = read<Id>("gather", w0 * children, wn * children);
      auto r = read<Id>("reverse", p0 * children, pn * children);
      auto parents = read<Id>("parents", p0, pn);
      for (Id k = 0; k < wn * children; ++k)
        gather.data_ptr<Id>()[w * children + k] =
            g[k] < 0 ? -1 : g[k] + p * children;
      for (Id k = 0; k < pn * children; ++k)
        reverse.data_ptr<Id>()[p * children + k] = r[k] + w * children;
      for (Id k = 0; k < pn; ++k) {
        TORCH_CHECK(parents[k] >= 0 && parents[k] < cn,
                    "Invalid fine-cell parent");
        child_rows.data_ptr<Id>()[b * nc + parents[k]] = p + k;
        dest.data_ptr<Id>()[p + k] = b * nc + parents[k];
      }
      std::fill_n(active.data_ptr<bool>() + p, pn, true);
      p += pn;
      w += wn;
      Id src = gids.data_ptr<Id>()[b];
      size_t header = 0;
      const char *source = "nominal";
      if (draw != Draw::Nominal) {
        bool training = draw == Draw::Training;
        Id pos = training ? 7 : 10, key = gi[b][training ? 6 : 7];
        TORCH_CHECK(draw_index >= 0 && draw_index < settings[pos + 1] &&
                        key >= 0 && key < settings[pos + 2],
                    "Unavailable surface draw");
        src = draw_index * settings[pos + 2] + key;
        header = settings[pos];
        source = training ? "training" : "validation";
      }
      std::copy_n(read<float>(source, src * points * 6, points * 6, header),
                  points * 6, surface.data_ptr<float>() + b * points * 6);
    }
    std::vector<torch::jit::IValue> gpu;
    for (auto &t :
         std::vector<Tensor>{coarse, pad, fine, gather, reverse, dest, active,
                             child_rows, meta("origins").index_select(0, gids),
                             meta("shapes").index_select(0, gids),
                             meta("pitches").index_select(0, gids),
                             meta("bounds").index_select(0, gids),
                             meta("conditions").index_select(0, rid), surface,
                             meta("areas").index_select(0, gids),
                             meta("reference").index_select(0, rid)})
      gpu.emplace_back(t.to(device));
    return gpu;
  }
};
