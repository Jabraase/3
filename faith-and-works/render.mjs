// Renders animation.html to MP4 (or QC stills).
//   node render.mjs qc 30 300 600 ...      -> writes qc_<frame>.png files
//   node render.mjs video out.mp4 [audio.wav]
// Requires playwright-core (PW_MODULE env can point at its install dir)
// and ffmpeg (FFMPEG env or `ffmpeg` on PATH).
import { spawn } from 'node:child_process';
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const pwPath = process.env.PW_MODULE || 'playwright-core';
const { chromium } = await import(
  pwPath.startsWith('/') ? pathToFileURL(pwPath).href : pwPath
);

const FPS = 30, TOTAL = 156 * FPS;
const mode = process.argv[2] || 'qc';

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM || undefined,
  args: ['--force-color-profile=srgb', '--disable-lcd-text', '--hide-scrollbars'],
});
const page = await browser.newPage({ viewport: { width: 1960, height: 1120 } });
await page.goto(pathToFileURL(resolve(here, 'animation.html')).href);
await page.evaluate(() => window.READY);

async function grab(frame){
  const dataUrl = await page.evaluate(f => {
    window.SEEK(f);
    return document.getElementById('stage').toDataURL('image/png');
  }, frame);
  return Buffer.from(dataUrl.slice('data:image/png;base64,'.length), 'base64');
}

if (mode === 'qc'){
  const frames = process.argv.slice(3).map(Number);
  mkdirSync(resolve(here, 'qc'), { recursive: true });
  for (const f of frames){
    writeFileSync(resolve(here, `qc/qc_${String(f).padStart(5,'0')}.png`), await grab(f));
    console.log('qc frame', f);
  }
} else {
  const out = process.argv[3] || 'faith_and_works.mp4';
  const audio = process.argv[4];
  const ff = process.env.FFMPEG || 'ffmpeg';
  const args = ['-y',
    '-f', 'image2pipe', '-framerate', String(FPS), '-i', '-',
    ...(audio ? ['-i', audio] : []),
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p',
    ...(audio ? ['-c:a', 'aac', '-b:a', '192k', '-shortest'] : []),
    '-movflags', '+faststart', out];
  const enc = spawn(ff, args, { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((res, rej) => enc.on('close', c => c === 0 ? res() : rej(new Error('ffmpeg exit ' + c))));
  const t0 = Date.now();
  for (let f = 0; f < TOTAL; f++){
    const buf = await grab(f);
    if (!enc.stdin.write(buf)) await new Promise(r => enc.stdin.once('drain', r));
    if (f % 300 === 0){
      const rate = (f + 1) / ((Date.now() - t0) / 1000);
      console.log(`frame ${f}/${TOTAL}  (${rate.toFixed(1)} fps, eta ${((TOTAL - f) / rate / 60).toFixed(1)} min)`);
    }
  }
  enc.stdin.end();
  await done;
  console.log('encoded', out, 'in', ((Date.now() - t0) / 60000).toFixed(1), 'min');
}
await browser.close();
