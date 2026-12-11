import {strict as assert} from 'node:assert';
import {test} from 'node:test';
import {bindCasePlayback} from '../web/case-playback.js';

test('saved playback restarts from the last frame and stops or loops at the end', t => {
  t.mock.timers.enable({apis:['setInterval']});
  const button = {};
  const timeline = {};
  const slider = {setAttribute() {}};
  const frames = [];
  const playback = bindCasePlayback({button,timeline,slider,time:{}});
  const sequence = {frameCount:3,index:2,delay:100,onSeek:index=>frames.push(index)};

  playback.setPlayback(sequence);
  assert.equal(timeline.hidden,false);
  button.onclick();
  t.mock.timers.tick(200);
  assert.deepEqual(frames,[0,1,2]);
  assert.equal(button.textContent,'播放结果');

  playback.setPlayback({...sequence,loop:true});
  button.onclick();
  t.mock.timers.tick(300);
  assert.deepEqual(frames.slice(-4),[0,1,2,0]);
  slider.value = 1;
  slider.oninput();
  t.mock.timers.tick(200);
  assert.equal(frames.at(-1),1);
  assert.equal(button.textContent,'播放结果');

  playback.setPlayback({frameCount:1,index:0});
  assert.equal(button.hidden,true);
  assert.equal(timeline.hidden,true);
});
