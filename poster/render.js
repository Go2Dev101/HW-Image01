// poster/poster.html -> PDF (A1 landscape, 1 หน้า) + PNG ไว้ดูตัวอย่าง
//   node poster/render.js [team]   (ไม่ใส่ = ใช้รหัสนักศึกษา เพราะไม่มีเลขทีม)
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const team = process.argv[2] || '69080702130';
  const dir = __dirname;
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 3179, height: 2245 } }); // 841x594 mm @ 96 dpi
  await page.goto('file://' + path.join(dir, 'poster.html'), { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  const pdf = path.join(dir, `ICE415_P${team}_poster.pdf`);
  await page.pdf({ path: pdf, width: '841mm', height: '594mm', printBackground: true, pageRanges: '1' });
  await page.screenshot({ path: path.join(dir, 'poster_preview.png') });
  // ตรวจว่าไม่มีช่องไหนล้น
  const over = await page.evaluate(() => [...document.querySelectorAll('.panel, .p8')]
    .filter(e => e.scrollHeight > e.clientHeight + 1)
    .map(e => (e.querySelector('h2') || {}).textContent + ` +${e.scrollHeight - e.clientHeight}px`));
  console.log(pdf, over.length ? 'OVERFLOW: ' + over.join(', ') : 'no overflow');
  await browser.close();
})();
