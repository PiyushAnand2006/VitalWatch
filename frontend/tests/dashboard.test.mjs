import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
let browser, server;
before(async () => {
  server = await createServer({
    configLoader: 'runner',
    server: { host: '127.0.0.1', port: 0, hmr: false, open: false },
  });
  await server.listen();
  browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL || 'chrome' });
});
after(async () => {
  await browser?.close();
  await server?.close();
});
function row(hour) {
  return {
    patient_id: 'S01',
    hour,
    vitals: {},
    forecast: {},
    score: 0.1,
    score_change: 0,
    alert: false,
    rule_alert: false,
    description: 'Synthetic test',
  };
}
async function dashboard(t) {
  const page = await browser.newPage();
  t.after(() => page.close());
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  t.after(() => assert.deepEqual(errors, []));
  const click = (name) => page.getByRole('button', { name, exact: true }).click();
  let socket;
  await page.route('**/api/v1/providers', (route) =>
    route.fulfill({ json: { external_llm_enabled: true, local_only: false } }),
  );
  await page.routeWebSocket('**/ws/replay', (ws) => {
    socket = ws;
    ws.onMessage(() =>
      ws.send(
        JSON.stringify({
          event: 'snapshot',
          session_id: 'one',
          sequence: 3,
          hour: 51,
          end_hour: 72,
          seconds_per_hour: 3,
          status: 'paused',
          patients: [row(51)],
          prediction: { units: {}, threshold: 0.2, horizon_hours: 6 },
        }),
      ),
    );
  });
  await page.route('**/S01/history', (route) => route.fulfill({ json: [49, 50, 51].map(row) }));
  await page.goto(server.resolvedUrls.local[0]);
  async function login() {
    await page.locator('input[type=password]').fill('synthetic');
    await click('Connect securely');
    await page.locator('.patient').waitFor();
  }
  await login();
  return { page, click, login, close: (code) => socket.close({ code }) };
}
test('History works in both directions and fits narrow screens', async (t) => {
  const { page, click } = await dashboard(t);
  const slider = page.locator('[type=range]');
  await page.locator('tbody tr').nth(2).waitFor({ state: 'attached' });
  await slider.press('Home');
  assert.equal(await slider.inputValue(), '49');
  assert.equal(await slider.isEnabled(), true);
  await slider.press('ArrowRight');
  assert.equal(await slider.inputValue(), '50');
  await click('Return to latest');
  await page.locator('canvas').waitFor();
  await page.locator('summary').click();
  for (const width of [1440, 768, 320]) {
    await page.setViewportSize({ width, height: 800 });
    await page.waitForFunction(() => document.documentElement.scrollWidth <= innerWidth);
    assert.ok(await page.locator('.tag').isVisible());
  }
});
test('Switching patients discards in-flight results, drafts and denied data', async (t) => {
  const { page, click } = await dashboard(t);
  await click('Documents');
  const patient = page.getByLabel('Authorized document patient ID');
  const draft = page.locator('textarea');
  let release;
  const held = new Promise((resolve) => {
    release = resolve;
  });
  await page.route('**/A/documents?*', async (route) => {
    await held;
    await route.fulfill({
      json: { items: [{ id: '1', source_name: 'A-only.txt', status: 'processed' }] },
    });
  });
  await patient.fill('A');
  await draft.fill('private');
  const start = page.waitForRequest('**/A/documents?*');
  const cancelled = page.waitForEvent('requestfailed', {
    predicate: (r) => r.url().includes('/A/documents'),
  });
  await click('Load documents');
  await start;
  await patient.fill('B');
  release();
  await cancelled;
  assert.equal(await draft.inputValue(), '');
  assert.equal(await page.locator('.doc').count(), 0);
  await page.route('**/B/documents?*', (route) => route.fulfill({ status: 403 }));
  await draft.fill('discard');
  await click('Load documents');
  await page.getByText(/Access denied/).waitFor();
  assert.equal(await draft.count(), 0);
});
test('Logout and expiry clear credentials and patient state', async (t) => {
  const { page, click, login, close } = await dashboard(t);
  await click('Documents');
  await page.getByLabel('Authorized document patient ID').fill('A');
  await page.locator('textarea').fill('private');
  await click('Disconnect');
  assert.equal(await page.locator('input').inputValue(), '');
  await login();
  await click('Documents');
  assert.equal(await page.getByLabel('Authorized document patient ID').inputValue(), '');
  assert.equal(await page.locator('textarea').inputValue(), '');
  await close(4401);
  await page.getByText(/Session expired/).waitFor();
  assert.equal(await page.locator('input').inputValue(), '');
});
test('Follow-up questions, new conversations and deletion are patient scoped', async (t) => {
  const { page, click } = await dashboard(t);
  const ids = [];
  await page.route('**/A/query', (route) => {
    ids.push(route.request().postDataJSON().conversation_id);
    return route.fulfill({
      json: { conversation_id: 'abc', result: { status: 'insufficient_evidence' } },
    });
  });
  await page.route('**/A/conversations/abc', (route) => route.fulfill({ status: 204 }));
  await click('Documents');
  await page.getByLabel('Authorized document patient ID').fill('A');
  async function ask() {
    await page.locator('textarea').fill('test');
    await click('Ask verified question');
    await page.locator('.result').waitFor();
  }
  await ask();
  await ask();
  await click('New conversation');
  await ask();
  assert.deepEqual(ids, [null, 'abc', null]);
  page.once('dialog', (dialog) => dialog.accept());
  const deletion = page.waitForRequest('**/A/conversations/abc');
  await click('Delete conversation');
  assert.equal((await deletion).method(), 'DELETE');
  await page.locator('.result').waitFor({ state: 'detached' });
  assert.equal(await page.locator('textarea').inputValue(), '');
});
test('Reconnect after a temporary backend outage', async (t) => {
  const { page, close } = await dashboard(t);
  await close(1013);
  await page.getByText(/Reconnecting/).waitFor();
  await page.locator('.status').filter({ hasText: 'Connected' }).waitFor();
  assert.equal(await page.locator('[role=alert]').count(), 0);
});

test('Empty reports and service failures have different guidance', async (t) => {
  const { page, click } = await dashboard(t);
  await click('Documents');
  await page.getByLabel('Authorized document patient ID').fill('demo-a');
  let offline = false;
  await page.route('**/demo-a/documents?*', (route) =>
    route.fulfill(offline ? { status: 500 } : { json: { items: [] } }),
  );
  await click('Load documents');
  await page.getByText(/Upload your first report/).waitFor();
  offline = true;
  await click('Load documents');
  await page.getByText(/document service is unavailable/).waitFor();
  assert.equal(await page.getByText(/Upload your first report/).count(), 0);
});

test('A denied replay ID can be replaced with the demo document ID', async (t) => {
  const { page, click } = await dashboard(t);
  await click('Documents');
  const patient = page.getByLabel('Authorized document patient ID');
  await page.route('**/S03/documents?*', (route) => route.fulfill({ status: 403 }));
  await page.route('**/demo-a/documents?*', (route) => route.fulfill({ json: { items: [] } }));
  await page.getByText(/External AI is enabled/).waitFor();
  await patient.fill('S03');
  await click('Load documents');
  await click('Use demo-a');
  assert.equal(await patient.inputValue(), 'demo-a');
  await click('Load documents');
  await page.getByText(/Upload your first report/).waitFor();
});
