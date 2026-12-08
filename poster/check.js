// ตรวจโปสเตอร์ตามหน้า "Exporting, Layout Rules and the Final Check" ของแม่แบบ
//   node poster/check.js
// ขนาดตัวอักษรต่ำสุด (pt) · พื้นที่ภาพเทียบข้อความ · สีที่ใช้ทั้งหมด · ช่องที่ล้น
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 3179, height: 2245 } });
  await page.goto('file://' + path.join(__dirname, 'poster.html'), { waitUntil: 'networkidle' });
  await page.evaluate(() => document.fonts.ready);
  const r = await page.evaluate(() => {
    const PT = 0.75;                       // 1 CSS px = 0.75 pt
    const sizes = [];                      // [pt, role, text]
    const role = el => {
      if (el.closest('.why em, .lbl em, .num')) return 'number badge';
      if (el.closest('h1')) return 'title';
      if (el.closest('h2')) return 'section header';
      if (el.closest('.refs')) return 'references';
      if (el.closest('svg')) return 'chart text';
      if (el.closest('.cap, figcaption, .lbl, .stage, .key, .lane, .qrcap, .charts .t')) return 'caption/label';
      if (el.closest('th')) return 'table header';
      if (el.closest('td')) return 'table cell';
      if (el.closest('.th')) return 'thai subtitle';
      if (el.closest('.header')) return 'header text';
      return 'body';
    };
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const t = walker.currentNode.textContent.trim();
      if (!t) continue;
      const el = walker.currentNode.parentElement;
      let px = parseFloat(getComputedStyle(el).fontSize);
      const svg = el.closest('svg');
      if (svg) px *= svg.getScreenCTM().a;  // หน่วย viewBox -> px บนหน้า
      sizes.push([+(px * PT).toFixed(1), role(el), t.slice(0, 40)]);
    }
    const min = {};
    for (const [pt, ro, t] of sizes) if (!(ro in min) || pt < min[ro][0]) min[ro] = [pt, t];

    // พื้นที่ภาพ (img + svg) เทียบพื้นที่ข้อความ (กล่องบรรทัดจริงของข้อความ)
    let imgA = 0, txtA = 0;
    for (const e of document.querySelectorAll('img, svg')) {
      if (e.closest('svg') && e.tagName.toLowerCase() !== 'svg') continue;
      const b = e.getBoundingClientRect(); imgA += b.width * b.height;
    }
    const w2 = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (w2.nextNode()) {
      const n = w2.currentNode;
      if (!n.textContent.trim() || n.parentElement.closest('svg')) continue;
      const rg = document.createRange(); rg.selectNodeContents(n);
      for (const b of rg.getClientRects()) txtA += b.width * b.height;
    }

    // สีทั้งหมดที่หน้าใช้
    const cols = new Set();
    for (const e of document.querySelectorAll('*')) {
      const s = getComputedStyle(e);
      for (const k of ['color', 'backgroundColor', 'borderTopColor', 'fill', 'stroke'])
        if (s[k] && !/rgba\(0, 0, 0, 0\)|none/.test(s[k]) && !(k === 'borderTopColor' && s.borderTopWidth === '0px')) cols.add(s[k]);
      for (const a of ['fill', 'stroke']) if (e.getAttribute && e.getAttribute(a)) cols.add(e.getAttribute(a));
    }
    const over = [...document.querySelectorAll('.panel, .p8')].filter(e => e.scrollHeight > e.clientHeight + 1)
      .map(e => (e.querySelector('h2') || {}).textContent);
    const figs = [...document.querySelectorAll('img, .panel > svg, .pipe, .charts svg')].length;
    return { min, imgA, txtA, cols: [...cols], over, panels: document.querySelectorAll('.panel, .p8').length };
  });
  console.log('min font size by role (pt):');
  for (const [k, [pt, t]] of Object.entries(r.min)) console.log(`  ${k.padEnd(15)} ${String(pt).padStart(5)}  "${t}"`);
  console.log(`image area / text area = ${(r.imgA / r.txtA).toFixed(2)}  (images ${(r.imgA / 1e6).toFixed(2)} Mpx², text ${(r.txtA / 1e6).toFixed(2)} Mpx²)`);
  console.log('panels:', r.panels, ' overflow:', r.over.length ? r.over.join(', ') : 'none');
  console.log('colours:', r.cols.join('  '));
  await browser.close();
})();
