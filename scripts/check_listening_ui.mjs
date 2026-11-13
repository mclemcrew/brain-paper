// Exercise the actual page script with an in-memory DOM; no listener data touched.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
class Element {
  constructor(){this.children=[];this.value='';this.disabled=false;this.textContent='';}
  append(...xs){this.children.push(...xs);}
  replaceChildren(){this.children=[];}
  setAttribute(){} addEventListener(){} pause(){} scrollIntoView(){} click(){}
}
const elements={}, storage=new Map(), downloads=[];
const data={id:'unit-test',pairs:Array.from({length:6},(_,i)=>({id:'p'+i,prompt:'Prompt '+i,files:{A:'a.wav',B:'b.wav'}}))};
const key=Object.fromEntries(data.pairs.map(p=>[p.id,{A:'base',B:'adapted'}]));
const context=vm.createContext({document:{getElementById:id=>elements[id]??=new Element(),createElement:()=>new Element(),querySelectorAll:()=>[]},
  localStorage:{getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v)},Blob,
  URL:{createObjectURL:b=>{downloads.push(b);return 'blob:test';},revokeObjectURL(){}},setTimeout:fn=>fn()});
const template=fs.readFileSync(new URL('./listening_test.html',import.meta.url),'utf8');
const code=template.split('<script>')[1].split('</script>')[0].replace('__DATA__',JSON.stringify(data)).replace('__KEY__',JSON.stringify(key));
vm.runInContext(code,context);
assert.equal(elements.reveal.disabled,true);
elements.reveal.onclick();assert.equal(downloads.length,0);
vm.runInContext(`for(const p of DATA.pairs){state.ratings[p.id]={A:{},B:{},preference:'A'};for(const m of metrics){state.ratings[p.id].A[m]='3';state.ratings[p.id].B[m]='4';}} delete state.ratings.p5.B.Usefulness;save();`,context);
assert.equal(elements.reveal.disabled,true);
elements.export.onclick();assert.ok(!('mapping' in JSON.parse(await downloads.at(-1).text())));
vm.runInContext(`state.ratings.p5.B.Usefulness='4';state.ratings.p0.preference='B';state.ratings.p1.preference='tie';state.ratings.p2.preference='neither';save();`,context);
assert.equal(elements.reveal.disabled,false);
elements.reveal.onclick();
assert.equal(elements.ratings.disabled,true);
assert.match(elements.result.textContent,/adapted 1, base 3, equally useful 1, neither 1/);
const result=JSON.parse(await downloads.at(-1).text());assert.equal(result.revealed,true);assert.deepEqual(result.mapping,key);
assert.equal(JSON.parse(storage.get('ravi-listening-unit-test')).revealed,true);
console.log('PASS: incomplete-rating gate, anonymous partial export, six-pair completion, reveal counts, rating lock, persistence, decoded export');
