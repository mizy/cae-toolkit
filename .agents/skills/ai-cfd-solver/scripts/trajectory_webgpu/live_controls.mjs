// @entry Follow the archived ramp, then hold the final controls and step size.
const controlWidth = 6;

export function liveControls(controls, times) {
  const intervals = times.length - 1;
  if (intervals < 1 || controls.length !== intervals * controlWidth ||
      !times.every((value, i) => Number.isFinite(value) && (!i || value > times[i - 1]))) {
    throw new Error('输入工况的时间轴无效');
  }
  const last = times[intervals];
  const dt = last - times[intervals - 1];
  return {
    at(step) {
      const offset = Math.min(step - 1, intervals - 1) * controlWidth;
      return controls.subarray(offset, offset + controlWidth);
    },
    time(step) {
      return step <= intervals ? times[step] : last + (step - intervals) * dt;
    },
  };
}
