/** Optional Excel renderer. First export the data with build_source_data.py.
 * Requires Node.js 22+ with @oai/artifact-tool 2.8.268 available locally.
 * Run node build_source_data.mjs rebuilt/sheets.json rebuilt/Source_Data.xlsx
 * Data are also available directly as CSV and JSON without this renderer.
 */
import fs from "node:fs/promises";
import path from "node:path";
import assert from "node:assert/strict";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";

const [source, destination, previews] = process.argv.slice(2);
if (!source || !destination) throw Error("Specify sheets.json and the new XLSX path.");
const records = JSON.parse(await fs.readFile(source, "utf8"));
const series = (name,n) => Array.from({length:n},(_,i)=>name+" "+(i+1));
assert.deepEqual(Object.keys(records),["Guide", ...series("Figure",6), ...series("Table",2), ...series("Supplementary Table",16)]);
try {
  await fs.access(destination);
  throw Error("The output must have a new filename.");
} catch (e) { if (e.code !== "ENOENT") throw e; }

const book = Workbook.create({ defaultFont: "Arial" });
const sizes = {
  "Guide": [200, 546, 366],
  "Figure 1": [78, 200, 125, 134, 77, 78, 126, 130, 128, 135],
  "Figure 2": [70, 128, 232, 176, 83, 90, 128, 121, 121],
  "Figure 3": [68, 148, 91, 223, 164, 98, 65, 70, 107, 112, 128, 128, 119, 140, 118, 118, 110, 115],
  "Figure 4": [66, 134, 92, 189, 128, 71, 122, 136, 136, 121, 121, 136, 136, 126, 118],
  "Figure 5": [73, 76, 230, 79, 95, 125, 119, 119, 120, 120, 135, 130, 130],
  "Figure 6": [77, 99, 147, 196, 198, 146, 125, 128, 128, 117, 120],
  "Table 1": [97, 267, 113, 123, 120, 110, 105, 110, 115, 111],
  "Table 2": [260, 78, 87, 123, 119, 119, 120, 115, 115, 127, 110, 119, 119],
  "Supplementary Table 2": [670, 193, 175],
  "Supplementary Table 4": [318, 175, 107, 307, 193, 82],
  "Supplementary Table 5": [511, 107, 256, 93],
  "Supplementary Table 6": [227, 68, 184, 154, 130, 130, 130, 173, 206, 206, 142],
  "Supplementary Table 7": [209, 163, 163, 163, 163, 163, 163],
  "Supplementary Table 8": [458, 206, 207, 199]
};
const A = i => String.fromCharCode(65+i);
const font = {name:"Arial", size:10, color:"#172933"};
const wrapLines = (s, width, head=false) => {
  if (!s || typeof s !== "string") return 1;
  const lim = Math.floor((width-14) / (head ? 8.3 : 7.5));
  let lines=0;
  for (const seg of s.split("\n")) {
    let count=0;
    lines++;
    for (const w of seg.split(/\s+/)) {
      if (count && count + w.length+1 > lim) { lines++;count=0; }
      if (w.length > lim) {
        lines+=Math.floor((w.length-1)/lim);
        count=(w.length-1)%lim+1;
      } else count+=w.length+(count?1:0);
    }
  }
  return lines;
};
let checks=[], formulas=[];
for (const [label, blocks] of Object.entries(records)) {
  const sh=book.worksheets.add(label);
  const printed = label.startsWith("Supplementary");
  const ncol=Math.max(...blocks.map(b => b.rows[0].length));
  const widths=Array.from({length:ncol}, (_,c) => {
    if (sizes[label]?.[c]) return sizes[label][c];
    const body=blocks.flatMap(b => b.rows.slice(1).filter(r=>r[1]!=null).map(r=>String(r[c]||"").length));
    const len=Math.max(0,...body);
    return Math.min(c===0 ? 374 : 285, Math.max(c===0 ? 155 : 103, len*7.3+30));
  });
  let row=0;
  const blocksToCheck=[];
  for (const [index,block] of blocks.entries()) {
    const m=block.rows[0].length, ht=block.rows.length;
    if(index) sh.getRangeByIndexes(row++,0,1,1).format.rowHeight=10;
    if(block.caption) {
      const head=sh.getRangeByIndexes(row++,0,1,m);
      const available=widths.slice(0,m).reduce((a,b)=>a+b,0);
      head.merge();
      head.getCell(0,0).values=[[block.caption]];
      head.format={font:{...font,bold:true,color:"#173F51"},fill:"#EDF3F6",verticalAlignment:"center",horizontalAlignment:"left",wrapText:true,rowHeight:Math.max(25,wrapLines(block.caption,available,true)*14+8)};
    }
    const box=sh.getRangeByIndexes(row,0,ht,m);
    box.values=block.rows;
    box.format={font,fill:"#FFFFFF",verticalAlignment:"center",wrapText:true,horizontalAlignment:"left"};
    if (printed) box.setNumberFormat("@");
    for (let j=0;j<m;j++) {
      const entries=block.rows.slice(1).map(r=>r[j]).filter(v=>v!=null);
      const numbers=entries.every(v=>typeof v==="number");
      const right= numbers || (printed && j>0 && entries.filter(v=>/^\s*[−—\d<>≥≤]/.test(v)).length>=entries.length*.5);
      const col=sh.getRangeByIndexes(row+1,j,ht-1,1);
      if(right) col.format.horizontalAlignment="right";
      if(label==="Supplementary Table 4" && j===3) col.format.horizontalAlignment="center";
      if(numbers && !printed) col.setNumberFormat(entries.every(Number.isInteger) ? "#,##0" : "0.0000");
    }
    const headers=sh.getRangeByIndexes(row,0,1,m);
    headers.format={font:{...font,bold:true,color:"#153748"},fill:"#DEEBF0",verticalAlignment:"center",horizontalAlignment:"center",wrapText:true,
      borders:{bottom:{style:"thin",color:"#7593A1"}}};
    for(let i=0;i<ht;i++) {
      const values=block.rows[i], current=row+i;
      const cells=sh.getRangeByIndexes(current,0,1,m);
      const group=printed && i>0 && values[0]!=null && values.slice(1).every(v=>v==null);
      if(group) {
        if(label==="Supplementary Table 7") cells.merge();
        cells.format={font:{...font,bold:true},fill:"#EFF4F6",wrapText:false,verticalAlignment:"center",horizontalAlignment:"left"};
      } else if(i>0 && i%2===0) cells.format.fill="#F4F7F8";
      const lines=group?1:Math.max(...values.map((v,j)=>wrapLines(v,widths[j],i===0)));
      cells.format.rowHeight=Math.max(i===0?30:19,Math.min(395,lines*13.5+(i===0?10:6)));
      if(label==="Table 1" && i>0 && values[4]!=null) {
        const r=current+1;
        const f='=IF(OR(C'+r+'="",D'+r+'="",D'+r+'=0),"n.a.",100*C'+r+'/D'+r+')';
        sh.getCell(current,4).formulas=[[f]];
        formulas.push({r, f, target:values[4]});
      }
    }
    blocksToCheck.push({row,m,ht,block});
    row+=ht;
  }
  for(let c=0;c<ncol;c++) sh.getRangeByIndexes(0,c,row,1).format.columnWidthPx=widths[c];
  sh.showGridLines=false;
  if(blocks.length===1 && row>=12) {
    sh.freezePanes.freezeRows(1);
    if (ncol>=8) sh.freezePanes.freezeColumns(label==="Figure 3" ? 3 : 2);
  }
  sh.printLayout={orientation:"landscape",fitToPage:true,fitToWidth:1,fitToHeight:row<=50?1:label==="Table 1"?3:0,paperSize:(ncol>=8||row>28)?8:9,
     margins:{left:.29,right:.29,top:.36,bottom:.36,header:.15,footer:.15}};
  checks.push({label,blocksToCheck,range:'A1:'+A(ncol-1)+Math.min(row,9)});
}
book.recalculate();
const output=await SpreadsheetFile.exportXlsx(book);
await output.save(destination);
const verified=await SpreadsheetFile.importXlsx(await FileBlob.load(destination));
const report = await verified.inspect({kind:"table",range:"'Table 2'!A1:M4",include:"values,formulas",tableMaxRows:4,tableMaxCols:13,maxChars:600});
console.log(report.ndjson);
const errs = await verified.inspect({kind:"match", searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!", options:{useRegex:true,maxResults:10},maxChars:360});
console.log(errs.ndjson);
let checked=0;
if(previews) await fs.mkdir(previews,{recursive:true});
for (const [si,{label,blocksToCheck,range}] of checks.entries()) {
  const sh=verified.worksheets.getItemAt(si);
  assert.equal(sh.name,label);
  for (const {row,m,ht,block} of blocksToCheck) {
    if(block.caption) {
      assert.equal(sh.getCell(row-1,0).values[0][0],block.caption);
      checked++;
    }
    const vals=sh.getRangeByIndexes(row,0,ht,m).values;
    for (const [i,record] of block.rows.entries()) for(const [j,token] of record.entries()) {
      const got=vals[i][j];
      if(typeof token==="number") assert(typeof got==="number" && Math.abs(got-token)<=1e-10,[label,row+i,j,token,got].join(" "));
      else assert.equal(got??null,token,[label,row+i,j,token,got].join(" "));
      if(token!=null) checked++;
    }
  }
  if(previews) {
    const crop=await verified.render({sheetName:label,range,scale:.9,format:"png"});
    await fs.writeFile(path.join(previews,String(si+1).padStart(2,"0")+".png"),new Uint8Array(await crop.arrayBuffer()));
  }
}
const table=verified.worksheets.getItem("Table 1");
for(const {r,f} of formulas) assert.equal(table.getRange("E"+r).formulas[0][0],f);
console.log(checked+" non-empty cells verified on "+checks.length+" sheets. "+formulas.length+" percentage formulas.");
