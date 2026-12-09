// @entry Load one conditional diffusion graph for the whole live workbench.
const channels = 5;
const contextWidth = 41;

export function bindFieldCoordinates(meta, wet) {
  const [nx, ny, nz] = meta.dims;
  const plane = nx * ny;
  const points = wet.length;
  const rowAt = new Int32Array(plane * nz).fill(-1);
  wet.forEach((cell, row) => { rowAt[cell] = row; });
  const adjacent = new Int32Array(points * 6);
  const coordinates = new Float32Array(points * 3);
  const noise = new Float32Array(points * channels);
  const phase = meta.phase_model === 'water-air';
  const pressureScale = phase ? 1000 * 9.80665 * ny * meta.spacing_m[1] : 1;
  const velocityScale = phase ? meta.velocity_scale_m_s : 1;
  const scale = [velocityScale, velocityScale, velocityScale, pressureScale, 1];
  const inputWidth = phase ? channels : channels - 1;
  const context = new Float32Array(points * contextWidth);
  for (let i = 0; i < points; i++) {
    const cell = wet[i];
    const x = cell % nx;
    const y = Math.floor(cell / nx) % ny;
    const z = Math.floor(cell / plane);
    const position = [(x + .5) / nx, (y + .5) / ny, (z + .5) / nz];
    coordinates.set(position, i * 3);
    const [u, v, w] = position;
    adjacent.set([
      x ? rowAt[cell - 1] : -1, x + 1 < nx ? rowAt[cell + 1] : -1,
      y ? rowAt[cell - nx] : -1, y + 1 < ny ? rowAt[cell + nx] : -1,
      z ? rowAt[cell - plane] : -1, z + 1 < nz ? rowAt[cell + plane] : -1,
    ], i * 6);
    for (let c = 0; c < channels; c++) {
      noise[i * channels + c] = Math.sin(2 * Math.PI * (3 * u + 2 * v + w) + c) +
        Math.cos(2 * Math.PI * (7 * u - 3 * v + 2 * w) + 2 * c);
    }
  }

  return {
    points, noise, inputWidth, scale,
    // The existing latent readout supplies coarse samples. The graph alone emits the displayed field.
    condition(samples) {
      if (samples.length !== points * inputWidth) throw Error('场特征与扩散解码坐标不匹配');
      for (let i = 0; i < points; i++) {
        const offset = i * contextWidth;
        const source = i * inputWidth;
        for (let c = 0; c < inputWidth; c++) {
          context[offset + c] = samples[source + c] / scale[c];
        }
        for (let n = 0; n < 6; n++) {
          const row = adjacent[i * 6 + n];
          for (let c = 0; c < inputWidth; c++) {
            context[offset + 5 + n * channels + c] = row < 0 ? 0 :
              (samples[row * inputWidth + c] - samples[source + c]) / scale[c];
          }
        }
        context[offset + 35] = coordinates[i * 3];
        context[offset + 36] = coordinates[i * 3 + 1];
        context[offset + 37] = coordinates[i * 3 + 2];
        context[offset + 38] = Number(phase);
        context[offset + 39] = Math.log(meta.velocity_scale_m_s);
        context[offset + 40] = Math.log(meta.spacing_m[0]);
      }
      return context;
    },
  };
}

export async function loadSharedFieldDecoder(ort, {url, sha256}) {
  const response = await fetch(url);
  if (!response.ok) throw Error('无法加载统一扩散模型');
  const graph = await response.arrayBuffer();
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', graph)),
    byte => byte.toString(16).padStart(2, '0')).join('');
  if (digest !== sha256) throw Error('统一扩散模型校验失败');
  const session = await ort.InferenceSession.create(graph, {executionProviders: ['webgpu'], logSeverityLevel: 3});

  return function bind(meta, indices) {
    const {points, noise, inputWidth, scale, condition} = bindFieldCoordinates(meta, indices);
    return async function decode(samples) {
      const contextTensor = new ort.Tensor('float32', condition(samples), [points, contextWidth]);
      const noiseTensor = new ort.Tensor('float32', noise, [points, channels]);
      let field;
      try {
        ({field} = await session.run({context: contextTensor, noise: noiseTensor}));
        const values = field.data;
        if (values.length !== points * channels) throw Error('统一扩散解码的输出通道不匹配');
        const output = new Float32Array(points * inputWidth);
        for (let row = 0; row < points; row++) {
          for (let c = 0; c < inputWidth; c++) {
            output[row * inputWidth + c] = values[row * channels + c] * scale[c];
          }
        }
        if (!output.every(Number.isFinite)) throw Error('统一扩散解码返回了非有限值');
        return output;
      } finally {
        contextTensor.dispose();
        noiseTensor.dispose();
        field?.dispose();
      }
    };
  };
}
