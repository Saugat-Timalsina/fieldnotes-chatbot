/* Optional UI check / recording. Install Playwright separately, then run:
 * node browser_checks.cjs [--record]
 * Start `python chat-hf.py --web` in another terminal first.
 */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

(async()=>{
  const record=process.argv.includes('--record');
  const out=path.join(__dirname,'demo');fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:true});
  const context=await browser.newContext({viewport:{width:1440,height:900},
    ...(record?{recordVideo:{dir:out,size:{width:1440,height:900}}}:{})});
  const page=await context.newPage();const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  async function ready(){await page.locator('#sendButton').waitFor();await page.waitForFunction(()=>!document.getElementById('sendButton').disabled);}
  async function send(text){
    await page.locator('#messageInput').fill(text);
    if(record)await pause(900);
    await page.locator('#sendButton').click();
    await page.waitForFunction(()=>!document.getElementById('sendButton').disabled,{},{timeout:120000});
    assert.equal(await page.locator('.pending').count(),0);
    console.log('Reply:',(await page.locator('.message.assistant .message-content').last().innerText()).slice(0,260));
    if(record)await pause(2400);
  }
  async function tokenCount(){return Number((await page.locator('#tokenCount').innerText()).replaceAll(',',''));}
  await page.goto(process.env.CHAT_URL||'http://127.0.0.1:7860');await ready();
  await page.locator('#newChat').click();await ready();
  assert.equal(await page.locator('#welcome').isVisible(),true);
  if(!record)await page.screenshot({path:path.join(out,'desktop-empty.png')});
  if(record)await pause(2200);
  await send('My name is Saugat. I am learning Python, and I prefer short explanations. Please remember that.');
  await send('Explain what a Python list is, with one small example.');
  await send('How is a tuple different from a list? Give me three short points.');
  const before=await tokenCount();
  await page.locator('#inspectContext').click();
  assert.equal(await page.locator('#contextDialog').isVisible(),true);
  if(record)await pause(2800);
  await page.locator('#closeContext').click();
  if(record)await pause(2200);
  await page.screenshot({path:path.join(out,record?'demo-before.png':'desktop-before.png')});
  await page.locator('#compactButton').click();await ready();
  const after=await tokenCount();
  assert(after<before,`Compaction did not shrink: ${before} → ${after}`);
  assert.equal(await page.locator('.message').count(),6,'Compaction removed the display transcript');
  assert.equal(await page.locator('#compactionResult').isVisible(),true);
  console.log('Compaction:',before,'→',after);
  await page.screenshot({path:path.join(out,record?'demo-after.png':'desktop-after.png')});
  if(record)await pause(4200);
  await send('What is my name, and what am I learning? Answer in one sentence.');
  const originalTitle=await page.locator('#chatTitle').innerText();
  await page.locator('#newChat').click();await ready();
  assert.equal(await page.locator('.message').count(),0);
  if(record){await pause(1200);await send('Give me a one-sentence definition of a chatbot.');}
  const original=page.locator('.chat-item').filter({has:page.locator('.chat-name',{hasText:originalTitle})});
  await original.click();await ready();
  assert.equal(await page.locator('.message').count(),8);
  await page.reload();await ready();
  assert.equal(await page.locator('.message').count(),8,'Reload lost saved messages');
  if(record)await pause(3200);
  if(!record){
    await page.route('**/api/chat',route=>route.abort());
    await page.locator('#messageInput').fill('Please keep my draft if the request fails.');
    await page.locator('#sendButton').click();await ready();
    assert.equal(await page.locator('#messageInput').inputValue(),'Please keep my draft if the request fails.');
    assert.equal(await page.locator('.message').count(),8);
    await page.unroute('**/api/chat');
    await page.locator('#messageInput').fill('');
    const auth=await page.evaluate(()=>TOKEN);
    const rejected=await page.request.post(new URL('/api/chat',page.url()).href,{data:{message:'too long '.repeat(6000)},headers:{'X-Chat-Token':auth}});
    assert.equal(rejected.status(),400);
    const unauthenticated=await page.request.post(new URL('/api/reset',page.url()).href,{data:{}});
    assert.equal(unauthenticated.status(),403);
    await page.setViewportSize({width:390,height:844});
    await page.reload();await ready();
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,'Mobile page overflows');
    await page.screenshot({path:path.join(out,'mobile-chat.png')});
    await page.locator('#contextToggle').click();
    assert.equal(await page.locator('#contextPanel').isVisible(),true);
    await page.screenshot({path:path.join(out,'mobile-context.png')});
    await page.locator('#contextToggle').click();
    await page.locator('#menuButton').click();
    assert.equal(await page.locator('#sidebar').isVisible(),true);
    await page.locator('#newChat').click();await ready();
    assert.equal(await page.locator('#welcome').isVisible(),true);
    assert.equal(await page.locator('#sidebar').isVisible(),false);
    await page.locator('#messageInput').fill('First line');
    await page.locator('#messageInput').press('Shift+Enter');
    assert((await page.locator('#messageInput').inputValue()).includes('\n'));
  }
  assert.deepEqual(errors,[],'Browser JavaScript errors');
  fs.writeFileSync(path.join(out,record?'recording-result.json':'browser-results.json'),JSON.stringify({before,after,saved:before-after,browserErrors:errors,recorded:record},null,2));
  const video=record?page.video():null;
  await context.close();if(video)console.log('Video:',await video.path());
  await browser.close();console.log('Browser checks passed.');
})().catch(error=>{console.error(error);process.exit(1);});
