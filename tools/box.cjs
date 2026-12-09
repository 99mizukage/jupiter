'use strict';
// Seals or opens any file with the key in DATA_KEY (base64, 32 bytes): gzip + AES-256-GCM, layout 'JPT1' + iv(12) + tag(16) + body,
// the same as data/matches.sealed. Results that hold game positions leave a job only sealed.
//   node tools/box.cjs seal <in> <out>      node tools/box.cjs open <in> <out>
const fs = require('fs'), zlib = require('zlib'), crypto = require('crypto');
const [cmd, input, output] = process.argv.slice(2);
const key = Buffer.from(process.env.DATA_KEY || '', 'base64');
if (key.length !== 32) throw Error('DATA_KEY is missing or not 32 bytes');
if (cmd === 'seal') {
  const iv = crypto.randomBytes(12), c = crypto.createCipheriv('aes-256-gcm', key, iv);
  const body = Buffer.concat([c.update(zlib.gzipSync(fs.readFileSync(input), {level: 9})), c.final()]);
  fs.writeFileSync(output, Buffer.concat([Buffer.from('JPT1'), iv, c.getAuthTag(), body]));
} else if (cmd === 'open') {
  const b = fs.readFileSync(input);
  if (b.subarray(0, 4).toString() !== 'JPT1') throw Error('not a sealed file');
  const d = crypto.createDecipheriv('aes-256-gcm', key, b.subarray(4, 16));
  d.setAuthTag(b.subarray(16, 32));
  fs.writeFileSync(output, zlib.gunzipSync(Buffer.concat([d.update(b.subarray(32)), d.final()])));
} else throw Error('usage: box.cjs seal|open <in> <out>');
