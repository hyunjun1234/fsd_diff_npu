#!/usr/bin/env node
// Board pictures for the README: renders the SVG plots in fab/svg (written by fab.py) to PNG files in fab/preview.
// Each SVG is drawn in headless Chromium on a white background at deviceScaleFactor 3, then ImageMagick crops the
// picture to the board outline and scales it to 1600 px width. Pictures above about 400 KB are reduced to a colour palette.
// Usage: node scripts/preview.js        (needs the playwright package and ImageMagick "convert")
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const { chromium } = require('playwright');

const ROOT = path.resolve(__dirname, '..');
const SVG = path.join(ROOT, 'fab', 'svg');
const OUT = path.join(ROOT, 'fab', 'preview');
const NAMES = ['assembly_top', 'L1_F.Cu', 'L2_In1.Cu_GND', 'L3_In2.Cu_PWR', 'L4_B.Cu'];
const CSS_WIDTH = 1100;            // drawing width on the page in CSS px (x3 = 3300 device px before the crop)
const OUT_WIDTH = 1600;            // width of the final PNG in px
const MAX_BYTES = 400 * 1024;
const PALETTES = [null, 128, 64, 32, 16, 8];   // null = full colour; tried in this order until the file is small enough

function convert(src, dst, colors) {
  const args = [src, '-trim', '+repage', '-resize', OUT_WIDTH + 'x', '-strip'];
  if (colors) args.push('-dither', 'None', '-colors', String(colors));
  args.push('-define', 'png:compression-level=9', dst);
  execFileSync('convert', args, { stdio: 'inherit' });
  return fs.statSync(dst).size;
}

(async () => {
  for (const n of NAMES) {
    if (!fs.existsSync(path.join(SVG, n + '.svg'))) throw new Error('missing ' + path.join(SVG, n + '.svg') + ' (run fab.py first)');
  }
  fs.rmSync(OUT, { recursive: true, force: true });
  fs.mkdirSync(OUT, { recursive: true });
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'veb_preview_'));
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: CSS_WIDTH + 40, height: 800 }, deviceScaleFactor: 3 });
    for (const n of NAMES) {
      const text = fs.readFileSync(path.join(SVG, n + '.svg'), 'utf8');
      const svg = text.slice(text.indexOf('<svg'));          // drop the XML prolog, the plot is inlined into the page
      await page.setContent('<!doctype html><html><head><style>html,body{margin:0;background:#fff}' +
        '#b{display:inline-block;background:#fff;padding:10px}#b svg{display:block;width:' + CSS_WIDTH + 'px;height:auto}' +
        '</style></head><body><div id="b">' + svg + '</div></body></html>');
      const raw = path.join(tmp, n + '.png');
      await page.locator('#b').screenshot({ path: raw });
      const dst = path.join(OUT, n + '.png');
      let size = 0, used = null;
      for (const c of PALETTES) {
        size = convert(raw, dst, c); used = c;
        if (size <= MAX_BYTES) break;
      }
      const dim = execFileSync('identify', ['-format', '%wx%h', dst]).toString();
      console.log(path.relative(ROOT, dst) + ': ' + dim + ' px, ' + Math.round(size / 1024) + ' KB' +
        (used ? ', ' + used + ' colours' : '') + (size > MAX_BYTES ? '  (still above the size limit)' : ''));
    }
  } finally {
    await browser.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
})().catch((e) => { console.error(e); process.exit(1); });
