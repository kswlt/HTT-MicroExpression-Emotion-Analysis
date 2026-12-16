import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1040})
    page.on('pageerror',lambda e:print('ERROR',e))
    page.on('console',lambda e:print(e.text[:120]) if e.type=='error' else None)
    page.goto('http://127.0.0.1:8765/')
    page.wait_for_selector('#slow',timeout=6000)
    def wait():
        for _ in range(100):
            if page.evaluate('v.readyState>1&&!v.seeking'):break
            page.wait_for_timeout(30)
        page.wait_for_timeout(130)
    wait()
    print(page.evaluate('[F, v.currentTime, v.readyState, idx, v.videoWidth]'))
    page.screenshot(path='tmp/view.png',full_page=True)
    def click(id):page.locator('#'+id).click()
    click('next');wait();print(page.evaluate('[F,v.currentTime]'))
    click('prev');wait()
    page.locator('#modes button').last.click();click('mesh');page.locator('#zoom button').nth(1).click()
    page.screenshot(path='tmp/grid.png')
    click('list');page.locator('.entry').nth(8).click();wait()
    assert page.evaluate('F===E[8].frames[2]')
    click('compare');assert page.locator('tr').count()>12;click('close')
    click('slow');page.wait_for_timeout(500);assert page.evaluate('document.querySelector("dialog video").readyState>1');click('close')
    click('plus');click('select')
    box=page.locator('#chart').bounding_box();x=box['x']+450;y=box['y']+80
    page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+100,y,steps=5);page.mouse.up()
    print(page.evaluate('[span,selection]'))
    click('loop');page.wait_for_timeout(530);print(page.evaluate('[F,v.paused,loop]'));click('play');click('reset')
    click('tracks');page.locator('#content input').nth(0).click();click('close')
    click('cands');page.locator('.click').nth(1).click();wait()
    print(page.evaluate('[F,visible.size]'))
    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(250)
    print(page.evaluate('[document.body.scrollWidth,innerWidth]'))
    browser.close()
