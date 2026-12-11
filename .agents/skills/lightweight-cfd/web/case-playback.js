const playbackLabel = '播放结果';

// @entry Bind saved-frame playback to the workbench controls.
export function bindCasePlayback({button,timeline,slider,time,label}) {
  let timer, playback;

  function pause() {
    clearInterval(timer);
    timer = undefined;
    button.textContent = playbackLabel;
  }

  function seek(index) {
    slider.value = index;
    playback.onSeek(index);
  }

  function play() {
    if (!playback || playback.frameCount < 2 || timer !== undefined) return;
    if (slider.value === slider.max) seek(0);
    button.textContent = '暂停';
    timer = setInterval(() => {
      const next = (Number(slider.value) + 1) % playback.frameCount;
      seek(next);
      if (!playback.loop && slider.value === slider.max) pause();
    },playback.delay);
  }

  button.onclick = () => timer === undefined ? play() : pause();
  slider.oninput = () => {
    pause();
    seek(Number(slider.value));
  };

  return {
    setPlayback(options) {
      playback = options;
      const available = options.frameCount > 1;
      timeline.hidden = button.hidden = !available;
      slider.disabled = button.disabled = !available || Boolean(options.disabled);
      slider.max = Math.max(0,options.frameCount - 1);
      slider.value = options.index;
      if (label) label.textContent = options.label ?? '物理时间';
      if (button.disabled) pause();
    },
    setTime(text) {
      time.textContent = text;
      slider.setAttribute('aria-valuetext',text);
    },
    play,
    pause,
  };
}
