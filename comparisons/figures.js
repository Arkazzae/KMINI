// From this directory, run node figures.js after installing the release figure dependencies.
const {fs, path, loadFonts, mark, rect, text, line, mono, amber, white, grey, muted, raster, grad, url} =
  require('../models/kmini-40m/benchmark/figures/draw')
const assert = require('node:assert/strict')
const read = file => fs.readFileSync(path.join(__dirname, file), 'utf8')
function chart(folder, name, title, tag, subtitle, headings, rows, note) {
  const w = 1540, h = 355 + 108 * rows.length
  let svg = '<defs>'+grad('k',[[0,'#e88d13'],[100,'#ffd472']])+'</defs>'+rect(0,0,w,h,'#0d0e10')
  svg += mark(61,48,50,amber)+text(131,91,title,52,700,white,-2)
  svg += mono(w-62,82,tag,22,muted,'end',500,0.8)
  svg += text(60,151,subtitle,27,400,grey,-0.45)
  const left = 501, step = 1005/headings.length
  svg += mono(61,225,'MODEL   /   PARAMETERS',20,muted,'start',500,0.7)
  headings.forEach(([label,n],j) => {
    const x = left + j*step
    svg += text(x,218,label,27,600,white,-0.55)+mono(x,247,n,20,muted)
  })
  rows.forEach(([label,info,cells,highlight],i) => {
    const top = 270+i*108
    if(highlight) svg += rect(38,top,1464,108,'#251e14',9)+rect(38,top+14,5,80,amber,2)
    else if(i===0 || !rows[i-1][3]) svg += line(60,top,w-60,top,'#303236',1.2)
    const color = highlight ? amber : white
    svg += text(61,top+47,label,31,600,color,-0.75)+mono(61,top+80,info,21,highlight?'#ffd790':muted)
    assert.equal(cells.length,headings.length)
    cells.forEach(([hits,total],j)=>{
      assert(hits>=0 && total>0 && hits<=total)
      const x=left+j*step, length=step-48, ratio=hits/total
      svg += text(x,top+51,(100*ratio).toFixed(1)+'%',33,600,color,-1)
      svg += mono(x+length,top+49,String(hits),22,highlight?'#ffd790':grey,'end')
      svg += rect(x,top+69,length,11,'#35373c',3)
      svg += rect(x,top+69,length*ratio,11,highlight?url('k'):'#b9bec5',3)
    })
  })
  svg += line(60,h-81,w-60,h-81,'#36383c',1.5)
  svg += text(60,h-31,note,23,400,grey,-0.14)
  svg += mono(w-60,h-31,'KMINI PROJECT',19,amber,'end',500,0.7)
  raster(path.join(__dirname,folder,name),w,h,svg,2310)
}

function intent() {
  const flags=JSON.parse(read('intent/hint3.json'))
  const names=[
    ['Arkazzae/KMINI-2.4M','KMINI 2.4M','2.40M  /  INT8'],
    ['minishlab/potion-base-2M','Potion Base 2M','1.89M'],
    ['minishlab/potion-base-8M','Potion Base 8M','7.56M'],
    ['sentence-transformers/all-MiniLM-L6-v2','all-MiniLM-L6-v2','22.71M'],
    ['sentence-transformers/static-retrieval-mrl-en-v1 (1024d)','Static Retrieval MRL','31.25M  /  1,024 dimensions'],
  ]
  const bots=['CureKart','PowerPlay11','SOFMattress']
  const rows=names.map(([key,label,info],i)=>{
    const bits=bots.map(bot=>flags[key][bot])
    assert.deepEqual(bits.map(s=>s.length),[459,309,253])
    const cells=[...bits,bits.join('')].map(s=>[s.split('1').length-1,s.length])
    return [label,info,cells,i===0]
  })
  chart('intent','hint3','Choosing the right intent','HINT3  /  V2',
    'Top-1 accuracy and correct answers on customer queries. Every request has a matching label.',
    [['CureKart','459 requests'],['PowerPlay11','309 requests'],['SOFMattress','253 requests'],['Overall','1,021 requests']],
    rows,'Desktop test. PowerPlay11 uses 55 labels, above the 32-option limit in the ESP8266 firmware.')
}

loadFonts().then(()=>{intent()})
