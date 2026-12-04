#include "dataset.h"
#include <ATen/DeviceAccelerator.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sys/file.h>
#include <sys/resource.h>
#include <thread>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/cuda.h>
#ifdef __APPLE__
#include <torch/mps.h>
#endif
#include <torch/nn/utils/clip_grad.h>

using Clock = std::chrono::steady_clock;
using Module = torch::jit::Module;
using Optim = torch::optim::AdamW;

void remap_device_constants(torch::jit::Block *block, torch::Device device) {
  for (auto *node : block->nodes()) {
    if (node->kind() == torch::jit::prim::Constant &&
        node->output()->type() == c10::DeviceObjType::get())
      node->s_(torch::jit::attr::value, device.str());
    for (auto *nested : node->blocks())
      remap_device_constants(nested, device);
  }
}

Module load_model(const fs::path &path, torch::Device device) {
  auto model = torch::jit::load(path.string(), torch::kCPU);
  // Tracing records the device used to create interpolation index tensors.
  for (const auto &module : model.modules())
    for (const auto &method : module.get_methods())
      remap_device_constants(method.graph()->block(), device);
  model.to(device);
  return model;
}

double wall(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}
double cpu_seconds() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0)
    throw std::runtime_error("getrusage failed");
  return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
         (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1e-6;
}

// CPU percentage is expressed relative to one core. Metal execution can overlap
// the wait.
class CpuBudget {
  double share_, cpu_ = cpu_seconds();
  Clock::time_point start_ = Clock::now();

public:
  explicit CpuBudget(double pct) : share_(pct / 100) {
    TORCH_CHECK(pct > 0 && pct <= 100, "CPU percentage must be in (0,100]");
  }
  void release() {
    const double pause = (cpu_seconds() - cpu_) / share_ - wall(start_);
    if (pause > 0)
      std::this_thread::sleep_for(std::chrono::duration<double>(pause));
    start_ = Clock::now();
    cpu_ = cpu_seconds();
  }
};

struct Metrics {
  double normalized = 0, absolute[2] = {}, square[2] = {};
  Id count[2] = {};
  double score() const { return normalized / (count[0] + count[1]); }
  void add(Tensor y, Tensor target, Tensor scale) {
    auto v = y.accessor<float, 2>();
    auto t = target.accessor<float, 2>();
    auto s = scale.data_ptr<float>();
    for (Id i = 0; i < y.size(0); ++i)
      for (int c = 0; c < 2; ++c)
        if (std::isfinite(t[i][c])) {
          TORCH_CHECK(std::isfinite(v[i][c]), "Nonfinite prediction");
          double e = double(v[i][c]) - t[i][c];
          normalized += (e / s[c]) * (e / s[c]);
          absolute[c] += std::abs(e);
          square[c] += e * e;
          ++count[c];
        }
  }
};

std::string epoch_name(Id epoch) {
  std::ostringstream s;
  s << "epoch-" << std::setw(3) << std::setfill('0') << epoch;
  return s.str();
}
Rows chunk(const Rows &rows, size_t i, size_t n) {
  return Rows(rows.begin() + i, rows.begin() + std::min(rows.size(), i + n));
}

class Trainer {
  Dataset &data_;
  CpuBudget budget_;
  torch::Device device_;
  std::vector<Tensor> params_;
  Tensor scale_;
  Id calls_ = 0;
  void trim() {
    if (++calls_ % 64 == 0)
      at::accelerator::emptyCache();
  }
  Tensor predict(const Rows &rows, Draw kind, Id draw) {
    return model.forward(data_.pack(rows, kind, draw, device_))
        .toTensor()
        .narrow(0, 0, rows.size());
  }

public:
  Module model;
  std::unique_ptr<Optim> optimizer;
  Trainer(Dataset &data, const fs::path &input, const fs::path &checkpoint,
          double cpu, torch::Device device)
      : data_(data), budget_(cpu), device_(device),
        scale_(data.scale.to(device)),
        model(load_model(checkpoint.empty() ? input / "initial.pt"
                                            : checkpoint / "model.pt",
                         device)) {
    std::map<std::string, Tensor> named;
    for (auto item : model.named_parameters()) {
      params_.push_back(item.value);
      named.emplace(item.name, item.value);
    }
    auto v = data.scalars.data_ptr<double>();
    auto opt = torch::optim::AdamWOptions(v[1])
                   .betas(std::make_tuple(v[3], v[4]))
                   .eps(v[5])
                   .weight_decay(v[6]);
    optimizer = std::make_unique<Optim>(params_, opt);
    if (!checkpoint.empty()) {
      torch::serialize::InputArchive archive;
      archive.load_from((checkpoint / "optimizer.pt").string(), device);
      optimizer->load(archive);
      return;
    }
    auto moments =
        torch::jit::load((input / "moments.pt").string(), torch::kCPU);
    std::ifstream names(input / "optimizer-names.txt");
    TORCH_CHECK(names, "Missing optimizer parameter names");
    std::string name;
    Id i = 0;
    while (std::getline(names, name)) {
      auto p = named.at(name);
      auto state = std::make_unique<torch::optim::AdamWParamState>();
      auto suffix = std::to_string(i++);
      state->step(moments.attr("step" + suffix).toTensor().item<Id>());
      state->exp_avg(moments.attr("exp_avg" + suffix).toTensor().to(device));
      state->exp_avg_sq(
          moments.attr("exp_avg_sq" + suffix).toTensor().to(device));
      optimizer->state()[p.unsafeGetTensorImpl()] = std::move(state);
    }
  }

  void set_lr(double lr) {
    for (auto &g : optimizer->param_groups())
      g.options().set_lr(lr);
  }
  std::pair<double, Id> train_batch(const Rows &batch, Id draw) {
    model.train();
    optimizer->zero_grad();
    Id observed =
        torch::isfinite(data_.labels.index_select(0, torch::tensor(batch)))
            .sum()
            .item<Id>();
    TORCH_CHECK(observed > 0, "Batch has no supervised labels");
    double total = 0;
    for (size_t i = 0; i < batch.size(); i += data_.settings[3]) {
      auto part = chunk(batch, i, data_.settings[3]);
      auto target =
          data_.labels.index_select(0, torch::tensor(part)).to(device_);
      auto mask = target.isfinite();
      auto y = predict(part, Draw::Training, draw);
      // Sum observed standardized errors, then normalize by the whole optimizer
      // batch.
      auto err = (y - torch::nan_to_num(target)) / scale_;
      auto loss =
          torch::where(mask, err.square(), torch::zeros_like(err)).sum();
      (loss / observed).backward();
      total += loss.item<double>();
      trim();
      budget_.release();
    }
    torch::nn::utils::clip_grad_norm_(params_, 1.0, 2.0, true);
    optimizer->step();
    at::accelerator::synchronizeDevice(device_.index());
    budget_.release();
    return {total, observed};
  }

  Metrics evaluate(const Rows &rows, Draw kind, Id draw,
                   std::ostream *output = nullptr) {
    torch::NoGradGuard guard;
    model.eval();
    Metrics metrics;
    for (size_t i = 0; i < rows.size(); i += data_.settings[3]) {
      auto part = chunk(rows, i, data_.settings[3]);
      auto y = predict(part, kind, draw).cpu().contiguous();
      metrics.add(y, data_.labels.index_select(0, torch::tensor(part)),
                  data_.scale);
      if (output) {
        auto a = y.accessor<float, 2>();
        for (size_t j = 0; j < part.size(); ++j)
          *output << part[j] << ',' << a[j][0] << ',' << a[j][1] << '\n';
      }
      trim();
      budget_.release();
    }
    return metrics;
  }
};

struct Lock {
  int fd;
  explicit Lock(const fs::path &p)
      : fd(open(p.c_str(), O_RDWR | O_CREAT, 0600)) {
    TORCH_CHECK(fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0,
                "Another trainer owns this output");
  }
  ~Lock() { close(fd); }
};

void metric_channels(std::ostream &o, const Metrics &v) {
  for (int i = 0; i < 2; ++i) {
    if (i)
      o << ',';
    o << (i ? "\"cl\":{" : "\"cd\":{") << "\"count\":" << v.count[i]
      << ",\"mae\":";
    if (v.count[i])
      o << v.absolute[i] / v.count[i]
        << ",\"rmse\":" << std::sqrt(v.square[i] / v.count[i]);
    else
      o << "null,\"rmse\":null";
    o << '}';
  }
}

void emit_metrics(std::ostream &o, Id epoch, double lr, double train, Id n,
                  const Metrics &v, double seconds, double cpu,
                  torch::Device device) {
  o << std::setprecision(12) << "{\"epoch\":" << epoch
    << ",\"train_standardized_mse\":" << train / n
    << ",\"validation_standardized_mse\":" << v.score() << ",\"lr\":" << lr
    << ",\"execution_device\":\"" << device.str() << "\""
    << ",\"observed_labels\":" << n << ",\"wall_seconds\":" << seconds
    << ",\"cpu_seconds\":" << cpu
    << ",\"cpu_percent_one_core\":" << 100 * cpu / seconds
    << ",\"validation\":{";
  metric_channels(o, v);
  o << "}}\n";
}

int main(int argc, char **argv) {
  // @entry train, benchmark, or export physical Cd/Cl predictions without a
  // Python runtime.
  try {
    TORCH_CHECK(
        argc >= 4,
        "Usage: native-coeff train|benchmark|verify|predict INPUT OUTPUT "
        "[--device mps|cuda] [--cpu-percent 30] [--batches 8] [--until EPOCH]");
    std::string mode = argv[1];
    fs::path input = argv[2], out = argv[3];
    double cpu = 30;
    Id batches = 8, until = 0;
#ifdef __APPLE__
    torch::Device device(torch::kMPS, 0);
#else
    torch::Device device(torch::kCUDA, 0);
#endif
    for (int i = 4; i < argc; i += 2) {
      TORCH_CHECK(i + 1 < argc, "Missing option value");
      std::string key = argv[i];
      if (key == "--cpu-percent")
        cpu = std::stod(argv[i + 1]);
      else if (key == "--device")
        device = torch::Device(argv[i + 1]);
      else if (key == "--batches")
        batches = std::stoll(argv[i + 1]);
      else if (key == "--until")
        until = std::stoll(argv[i + 1]);
      else
        TORCH_CHECK(false, "Unknown option ", key);
    }
    TORCH_CHECK(mode == "train" || mode == "benchmark" || mode == "predict" ||
                    mode == "verify",
                "Unknown command");
    auto priority = getpriority(PRIO_PROCESS, 0);
    if (priority < 12)
      setpriority(PRIO_PROCESS, 0, 12);
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    bool available = device.is_cuda() && torch::cuda::is_available();
#ifdef __APPLE__
    available = available || (device.is_mps() && torch::mps::is_available());
#endif
    TORCH_CHECK(available, "Requested accelerator unavailable: ", device);
    if (!device.has_index())
      device.set_index(0);
    torch::jit::setGraphExecutorOptimize(false);
    fs::create_directories(out);
    Lock lock(out / ".lock");
    std::ifstream signature(input / "export.json");
    TORCH_CHECK(signature, "Missing native export identity");
    std::string identity((std::istreambuf_iterator<char>(signature)), {});
    if (fs::exists(out / "input.json")) {
      std::ifstream f(out / "input.json");
      std::string prior((std::istreambuf_iterator<char>(f)), {});
      TORCH_CHECK(prior == identity,
                  "Output belongs to a different native input bundle");
    } else {
      std::ofstream(out / "input.partial") << identity;
      fs::rename(out / "input.partial", out / "input.json");
    }
    Dataset data(input);
    Id completed = data.settings[0], epochs = data.settings[1],
       batch = data.settings[2], best_epoch = data.settings[6];
    double best = data.scalars[0].item<double>();
    fs::path selected = input / "initial-best.pt", latest;
    for (Id e = completed + 1; e <= epochs; ++e) {
      auto dir = out / epoch_name(e);
      if (!fs::exists(dir))
        break;
      std::ifstream score_file(dir / "score");
      double score;
      TORCH_CHECK(score_file >> score &&
                      fs::is_regular_file(dir / "optimizer.pt") &&
                      fs::is_regular_file(dir / "model.pt"),
                  "Incomplete native checkpoint");
      if (score < best) {
        best = score;
        best_epoch = e;
        selected = dir / "model.pt";
      }
      completed = e;
      latest = dir;
    }
    Trainer trainer(data, input, latest, cpu, device);
    if (mode == "verify") {
      auto start = Clock::now();
      double c0 = cpu_seconds();
      auto score =
          trainer.evaluate(data.ids("validation_rows"), Draw::Nominal, 0);
      std::ofstream file(out / "verify.json");
      double duration = wall(start), used = cpu_seconds() - c0;
      file << std::setprecision(12) << "{\"epoch\":" << completed
           << ",\"wall_seconds\":" << duration << ",\"cpu_seconds\":" << used
           << ",\"cpu_percent_one_core\":" << 100 * used / duration
           << ",\"validation_standardized_mse\":" << score.score()
           << ",\"validation\":{";
      metric_channels(file, score);
      file << "}}\n";
      return 0;
    }
    if (mode == "benchmark") {
      Id epoch = std::min(completed + 1, epochs);
      auto order = data.epoch_order(epoch);
      TORCH_CHECK(batches > 0 && size_t(batches * batch) <= order.size(),
                  "Invalid benchmark length");
      double base = data.scalars[1].item<double>(),
             floor = data.scalars[2].item<double>();
      trainer.set_lr(floor +
                     (base - floor) *
                         (1 + std::cos(std::acos(-1.) * (epoch - 1) / epochs)) *
                         .5);
      auto start = Clock::now();
      double c0 = cpu_seconds(), loss = 0;
      Id n = 0;
      for (Id b = 0; b < batches; ++b) {
        auto m = trainer.train_batch(chunk(order, b * batch, batch), epoch - 1);
        loss += m.first;
        n += m.second;
      }
      double duration = wall(start), used = cpu_seconds() - c0;
      std::ofstream bench(out / "benchmark.json");
      bench << std::setprecision(12) << "{\"batches\":" << batches
            << ",\"rows\":" << batches * batch << ",\"loss\":" << loss / n
            << ",\"wall_seconds\":" << duration << ",\"cpu_seconds\":" << used
            << ",\"cpu_percent_one_core\":" << 100 * used / duration << "}\n";
      trainer.model.save((out / "probe-after.pt").string());
      return 0;
    }
    if (mode == "train") {
      auto stop = until ? until : epochs;
      TORCH_CHECK(stop >= completed && stop <= epochs, "Invalid end epoch");
      for (Id e = completed + 1; e <= stop; ++e) {
        auto start = Clock::now();
        double c0 = cpu_seconds();
        double base = data.scalars[1].item<double>(),
               floor = data.scalars[2].item<double>();
        double lr =
            floor + (base - floor) *
                        (1 + std::cos(std::acos(-1.) * (e - 1) / epochs)) * .5;
        trainer.set_lr(lr);
        auto order = data.epoch_order(e);
        double total = 0;
        Id count = 0;
        for (size_t i = 0; i < order.size(); i += batch) {
          auto [loss, n] = trainer.train_batch(chunk(order, i, batch), e - 1);
          total += loss;
          count += n;
        }
        auto val =
            trainer.evaluate(data.ids("validation_rows"), Draw::Nominal, 0);
        auto dir = out / epoch_name(e), tmp = dir;
        tmp += ".partial";
        fs::create_directories(tmp);
        trainer.model.save((tmp / "model.pt").string());
        torch::serialize::OutputArchive archive;
        trainer.optimizer->save(archive);
        archive.save_to((tmp / "optimizer.pt").string());
        std::ofstream(tmp / "score") << std::setprecision(17) << val.score();
        std::ofstream stats(tmp / "metrics.json");
        emit_metrics(stats, e, lr, total, count, val, wall(start),
                     cpu_seconds() - c0, device);
        stats.close();
        fs::rename(tmp, dir);
        if (val.score() < best) {
          best = val.score();
          best_epoch = e;
          selected = dir / "model.pt";
        }
        std::cout << "epoch " << e << "/" << epochs << " val " << val.score()
                  << " best " << best_epoch << std::endl;
      }
      return 0;
    }
    trainer.model = load_model(selected, device);
    auto predict_to = [&](const fs::path &path, const Rows &rows, Draw draw,
                          Id index) {
      auto tmp = path;
      tmp += ".partial";
      std::ofstream file(tmp);
      file << std::setprecision(10) << "row,cd,cl\n";
      trainer.evaluate(rows, draw, index, &file);
      file.close();
      fs::rename(tmp, path);
    };
    predict_to(out / "nominal-train.csv", data.ids("train_rows"), Draw::Nominal,
               0);
    predict_to(out / "nominal-val.csv", data.ids("validation_rows"),
               Draw::Nominal, 0);
    auto offsets = data.ids("offsets");
    for (size_t i = 0; i < offsets.size(); ++i)
      predict_to(out / ("wheel-" + std::to_string(offsets[i]) + ".csv"),
                 data.ids("wheel_rows"), Draw::Validation, i);
    std::ofstream(out / "selected.txt") << best_epoch << '\n'
                                        << selected.string() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
