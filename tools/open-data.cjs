'use strict';
// Opens data/matches.sealed with the key in the DATA_KEY environment variable (base64, 32 bytes) and writes data/matches.json.
// node tools/open-data.cjs
const fs = require('fs'), path = require('path'), zlib = require('zlib'), crypto = require('crypto');
const file = path.join(__dirname, '..', 'data', 'matches.sealed'), b = fs.readFileSync(file);
if (b.subarray(0, 4).toString() !== 'JPT1') throw Error('not a sealed data file');
const key = Buffer.from(process.env.DATA_KEY || '', 'base64');
if (key.length !== 32) throw Error('DATA_KEY is missing or not 32 bytes');
const d = crypto.createDecipheriv('aes-256-gcm', key, b.subarray(4, 16));
d.setAuthTag(b.subarray(16, 32));
const json = zlib.gunzipSync(Buffer.concat([d.update(b.subarray(32)), d.final()]));
fs.writeFileSync(path.join(__dirname, '..', 'data', 'matches.json'), json);
console.log('matches:', JSON.parse(json).length);
