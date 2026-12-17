// Compare visible page content against the static Oceanus result for one public event
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const { execFileSync } = require('node:child_process');
const path = require('node:path');

const source = 'https://earthquake.usgs.gov/earthquakes/eventpage/us6000m0xl/region-info';
const origin = new URL(source).origin;
const distance = /Anamizu,?\s+Ishikawa,?\s+Japan\s+43\.3\s*km/i;

async function main() {
    const python = process.env.OCEANUS_PYTHON || '.venv/bin/python';
    const staticResult = execFileSync(python, ['-c', [
        'import sys',
        'from agent_core.tools.fetch import fetch_page',
        'url = sys.argv[1]',
        'print(fetch_page(url, on_fetch_approval=lambda requested: requested == url))',
    ].join('\n'), source], { cwd: path.resolve(__dirname, '..'), encoding: 'utf8', timeout: 65000 });
    const pageText = JSON.parse(staticResult);
    const browser = await chromium.launch({ chromiumSandbox: true });
    try {
        const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: false });
        await context.route('**/*', async route => {
            const request = route.request();
            if (request.method() === 'GET' && new URL(request.url()).origin === origin) {
                await route.continue();
            } else {
                await route.abort();
            }
        });
        const page = await context.newPage();
        await page.goto(source, { waitUntil: 'domcontentloaded', timeout: 30000 });
        await page.waitForFunction(pattern => new RegExp(pattern, 'i').test(document.body.innerText),
            distance.source, { timeout: 30000 });
        const visible = await page.locator('body').innerText();
        const evidence = visible.match(distance);
        if (page.url() !== source || pageText.truncated || distance.test(pageText.content) || !evidence) {
            throw new Error('Expected the nearby-place distance only in the rendered event page.');
        }
        console.log(JSON.stringify({
            source: page.url(), staticCharacters: pageText.content.length,
            staticTruncated: pageText.truncated, renderedEvidence: evidence[0].replace(/\s+/g, ' '),
        }, null, 2));
    } finally {
        await browser.close();
    }
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
