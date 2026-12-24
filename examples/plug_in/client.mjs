// Feel a room from JavaScript. Node 18 or later, nothing to install.
//   elephant serve &
//   node examples/plug_in/client.mjs
const base = process.env.ELEPHANT_URL ?? 'http://127.0.0.1:4073';

const messages = [
  { author: 'anna', text: 'the boat is home, thanks everyone' },
  { author: 'ben', text: 'haha, cheers! proud of this crew' },
];

const reply = await fetch(`${base}/read`, {
  method: 'POST',
  body: JSON.stringify({ room: 'harbour', messages }),
});
const reading = await reply.json();
if (!reply.ok) throw new Error(reading.error);
console.log(reading.says);
console.log(reading.dials);
