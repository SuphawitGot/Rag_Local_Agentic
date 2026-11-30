import test from 'node:test';
import assert from 'node:assert/strict';
import { reportBlob } from '../src/api/report.js';

test('report download keeps Thai text and Markdown type', async () => {
  const blob = reportBlob({ markdown: '# รายงานโครงการ: brass rod\n- [1] brass rod.pdf, หน้า 3\n' });
  assert.equal(blob.type, 'text/markdown;charset=utf-8');
  assert.match(await blob.text(), /รายงานโครงการ: brass rod/);
});
