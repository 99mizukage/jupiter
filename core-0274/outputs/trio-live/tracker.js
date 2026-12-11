(function(root){
 'use strict';
 const A=typeof module!=='undefined'?require('./adapter.js'):root.TrioAdapter;
 const ranks=['A','10','K','Q','J','9','8','7','6'];
 const points=c=>({A:11,'10':10,K:4,Q:3,J:2}[c.slice(0,-1)]||0);
 class Tracker{
  constructor(){this.started=false;this.scores=[0,0];this.complete=false;this.reason='Ожидаю раздачу';this.round=0;this.known=new Map();this.used=new Set();this.ids=new Set();this.base=[0,0];this.pendingAt=null;this.game='';}
  update(raw,game='',now=Date.now()){
   const ids=new Set(raw.cards.map(c=>c.id).filter(Boolean));
   if(ids.size<2)return this.snapshot(raw);
   const counts=raw.counts;
   if(!Array.isArray(counts)||counts.length!==2||!counts.every(n=>Number.isInteger(n)&&n>=0&&n<=36)||counts[0]+counts[1]>36){this.complete=false;this.reason='Не удалось прочитать счётчики взяток';return this.snapshot(raw);}
   const fresh=!this.started||game!==this.game||(ids.size>=10&&this.ids.size>=10&&![...ids].some(id=>this.ids.has(id)));
   if(fresh){this.suspended=false;this.started=true;this.game=game;this.round++;this.ids=ids;this.known=new Map();this.used=new Set();this.scores=[0,0];this.base=counts.slice();this.pendingAt=null;this.complete=counts[0]+counts[1]===0;this.reason=this.complete?'Учёт с начала раздачи':'Подключение посреди раздачи: показаны только учтённые очки';}
   for(const c of raw.cards){if(c.visible!=='yes')continue;const code=A.cardCode(c.image);if(code)this.known.set(c.id,{code,retired:c.loc==='middle'&&c.active==='no'});}
   const retired=[...this.known].filter(([,v])=>v.retired);
   if(this.suspended)return this.snapshot(raw);
   if(fresh){for(const [id] of retired)this.used.add(id);if(retired.length&&counts[0]+counts[1]===0){this.complete=false;this.reason='Начало раздачи не подтверждено';}}
   const delta=counts.map((n,i)=>n-this.base[i]);
   if(delta.some(n=>n<0)){this.complete=false;this.reason='Счётчики изменились неожиданно; ожидаю новую раздачу';return this.snapshot(raw);}
   const n=delta[0]+delta[1],unassigned=retired.filter(([id])=>!this.used.has(id));
   if(n>0){
    if(this.pendingAt===null)this.pendingAt=now;
    if(unassigned.length===n&&(delta[0]===0||delta[1]===0)&&n%2===0){
     const who=delta[0]>0?0:1, codes=unassigned.map(([,c])=>c.code);
     if(new Set(codes).size!==codes.length){this.complete=false;this.reason='Повтор карт в данных взятки';}
     else this.scores[who]+=codes.reduce((s,c)=>s+points(c),0);
     unassigned.forEach(([id])=>this.used.add(id));this.base=counts.slice();this.pendingAt=null;
    }else if(now-this.pendingAt>1800){
     this.complete=false;this.suspended=true;this.reason='Взятка не восстановлена: счёт заморожен до следующей раздачи';
     unassigned.forEach(([id])=>this.used.add(id));this.base=counts.slice();this.pendingAt=null;
    }
   }
   if(this.scores[0]+this.scores[1]>120){this.complete=false;this.reason='Ошибка согласованности счёта';}
   return this.snapshot(raw);
  }
  snapshot(raw){
   const trump=raw.trump,suits={};
   const list=raw.cards.filter(c=>c.visible==='yes').map(c=>({...c,code:A.cardCode(c.image)}));
   for(const suit of ['S','H','D','C']){
    const groups={hand:[],played:[],table:[],open:[],unknown:[]};
    for(const r of ranks){const code=r+suit;
    if(list.some(c=>c.code===code&&c.owner==='player'&&c.loc==='hand'))groups.hand.push(code);
    else if([...this.known.values()].some(c=>c.code===code&&c.retired))groups.played.push(code);
    else if(list.some(c=>c.code===code&&c.loc==='middle'&&c.active==='yes'))groups.table.push(code);
    else if(list.some(c=>c.code===code&&c.owner==='table'&&c.loc==='table'))groups.open.push(code);
    else groups.unknown.push(code);
    }
    suits[suit]=groups;
   }
   const groups=suits[trump]||{hand:[],played:[],table:[],open:[],unknown:[]};
   return {scores:this.scores.slice(),complete:this.complete&&this.pendingAt===null,reason:this.pendingAt!==null?'Взятка обновляется…':this.reason,round:this.round,trump,groups,suits};
  }
 }
 if(typeof module!=='undefined')module.exports={Tracker};else root.TrioTracker={Tracker};
})(typeof globalThis!=='undefined'?globalThis:this);
