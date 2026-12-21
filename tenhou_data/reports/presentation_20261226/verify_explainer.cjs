const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor() { this.children=[]; this.dataset={}; this.listeners={}; this.attributes={}; this.classList={add(){}}; }
  append(child) { this.children.push(child); }
  replaceChildren() { this.children=[]; }
  setAttribute(key,value) { this.attributes[key]=value; }
  addEventListener(key,fn) { this.listeners[key]=fn; }
}
const elements = Object.fromEntries(['actual','predicted','prediction-label','match','status'].map(k=>[k,new Element()]));
const buttons = ['correct','changed'].map(value=>{ const e=new Element();e.dataset.case=value;return e; });
const root = {
  querySelector(selector) {
    if(selector==='[data-hand="actual"]') return elements.actual;
    if(selector==='[data-hand="predicted"]') return elements.predicted;
    for(const key of ['prediction-label','match','status']) if(selector===`[data-${key}]`) return elements[key];
    throw new Error('Unknown selector: '+selector);
  },
  querySelectorAll(selector) { assert.equal(selector,'[data-case]');return buttons; }
};
const document = {getElementById(id){assert.equal(id,'mahjong-purpose-20261226');return root;},createElement(){return new Element();}};
const window = {addEventListener(){}};
vm.runInNewContext(script,{document,window});
const count = e=>e.children.reduce((sum,group)=>sum+group.children.length,0);
assert.equal(count(elements.actual),13);
assert.equal(count(elements.predicted),13);
assert.equal(elements.match.textContent,'12 / 13枚');
assert.equal(elements.status.textContent,'テンパイ判定：不一致');
buttons[0].listeners.click();
assert.equal(count(elements.predicted),13);
assert.equal(elements.match.textContent,'13 / 13枚');
assert.equal(elements.status.textContent,'テンパイ判定：一致');
buttons[1].listeners.click();
assert.equal(count(elements.predicted),13);
assert.equal(elements.match.textContent,'12 / 13枚');
assert.equal(buttons[1].attributes['aria-pressed'],'true');
process.stdout.write('EXPLAINER_INTERACTION_PASSED: same13tiles, switch12to13matches, statuschanges\n');
