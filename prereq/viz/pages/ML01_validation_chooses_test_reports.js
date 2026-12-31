/* ML01 uses separate, explicitly named fixtures for fitting, splitting, leakage and the bound. */
(function () {
  'use strict';
  const C = Viz.colors, ys = [1, 2, 2], mean = MathX.mean(ys);
  const rows = [[0,0],[0,2],[1,1],[1,3],[2,2],[2,4],[1,1],[0,2]];
  const train = [0,5,7,2], validation = [1,6], test = [4,3];
  const rules = [x => 7/4, x => 8/11 + 15*x/11], names = ['constant', 'line'];
  const mse = (f, ids) => MathX.mean(ids.map(i => (f(rows[i][0]) - rows[i][1]) ** 2));
  const costs = (c, abs) => ys.reduce((a, y) => a + (abs ? Math.abs(c-y) : (c-y)**2), 0);
  const radius = n => Math.sqrt(Math.log(40) / (2 * MathX.clamp(Math.round(n), 60, 2952)));
  const center = .10541200880758807, base = { phase: 0, c: 1, abs: false, revealTest: false, leak: false, outcome: 3, raw: 6, n: 738 };
  const start = (api, v, target) => { api.set(Object.assign({}, base, v)); if (target) api.animate(target, 2200, 'inOut'); };
  function panel(p, l, r, lo, hi, low, high, title, axis) {
    const B=p.bounds(), X=u=>B.xmin+u*(B.xmax-B.xmin), Y=v=>B.ymin+v*(B.ymax-B.ymin);
    const x=v=>X(l+(r-l)*(v-lo)/(hi-lo)), y=v=>Y(.16+.65*(v-low)/(high-low));
    p.line(x(lo),y(low),x(hi),y(low),{color:C.dim,width:1}); p.line(x(lo),y(low),x(lo),y(high),{color:C.dim,width:1});
    p.text(title,X((l+r)/2),Y(.91),{align:'center',size:13}); p.text(axis,X((l+r)/2),Y(.06),{align:'center',size:12,color:C.dim});
    [low,high].forEach(v=>p.text(String(v),x(lo),y(v),{align:'right',dx:-5,size:11,color:C.dim}));
    return {x,y};
  }
  Viz.page({
    view: { xmin:0, xmax:1, ymin:0, ymax:1, margin:0 }, state:base,
    draw(p,s) {
      p.clear(); const phase=MathX.clamp(Math.round(s.phase),0,7);
      if (phase<=2) {
        const A=panel(p,.07,.47,0,2,0,3,'Training targets','input x: 0 to 2');
        if (phase>0) {
          ys.forEach((y,i)=>{
            const dy=Math.abs(A.y(y)-A.y(s.c)), B=p.bounds(), w=dy*p.h/p.w*(B.xmax-B.xmin)/(B.ymax-B.ymin), sign=i===2?-1:1;
            if (!s.abs) p.rect(A.x(i),Math.min(A.y(y),A.y(s.c)),sign*w,dy,{color:C.orange,fill:C.orange,fillAlpha:.13,width:1});
            p.line(A.x(i),A.y(y),A.x(i),A.y(s.c),{color:C.orange});
          });
          p.line(A.x(0),A.y(s.c),A.x(2),A.y(s.c),{color:C.blue,width:3});
          const Q=panel(p,.61,.95,.5,2.5,0,5,'Total '+(s.abs?'absolute':'squared')+' error','constant c: 0.5 to 2.5');
          p.path(MathX.linspace(.5,2.5,160).map(c=>[Q.x(c),Q.y(costs(c,s.abs))]),{color:C.blue});
          p.dot(Q.x(s.c),Q.y(costs(s.c,s.abs)),{color:C.yellow,r:6});
        }
        ys.forEach((y,i)=>p.dot(A.x(i),A.y(y),{color:C.teal,r:6}));
      } else if (phase<=4) {
        const A=panel(p,.07,.47,0,2,0,4.2,'Split rows: x and y','input x: 0 to 2');
        // Concentric rings preserve both identities at repeated coordinates.
        [[train,C.teal,5],[validation,C.orange,9],[test,C.purple,6]].forEach(([ids,color,r])=>ids.forEach(i=>p.dot(A.x(rows[i][0]),A.y(rows[i][1]),{color,r,ring:color!==C.teal})));
        if (phase===4) {
          rules.forEach((f,k)=>p.line(A.x(0),A.y(f(0)),A.x(2),A.y(f(2)),{color:k?C.dim:C.blue,width:k?1:3,dash:k?[4,4]:[]}));
          const Q=panel(p,.61,.95,-.5,1.5,0,1.6,'Candidate MSE','constant                line');
          rules.forEach((f,k)=>{
            p.rect(Q.x(k-.26),Q.y(0),Q.x(k-.03)-Q.x(k-.26),Q.y(mse(f,validation))-Q.y(0),{fill:C.orange,color:C.orange});
            if (s.revealTest && k===0) p.rect(Q.x(k+.03),Q.y(0),Q.x(k+.26)-Q.x(k+.03),Q.y(mse(f,test))-Q.y(0),{fill:C.purple,color:C.purple});
          });
        }
      } else if (phase===5) {
        const k=MathX.clamp(Math.round(s.outcome),0,5), support=rows.slice(0,6), [xx,yy]=support[k];
        const pick=s.leak?(yy===xx?0:1):0;
        const A=panel(p,.07,.47,0,2,0,4,'One-row test: separate example','input x: 0 to 2');
        [0,1].forEach(j=>p.line(A.x(0),A.y(2*j),A.x(2),A.y(2+2*j),{color:j===pick?C.blue:C.dim,width:j===pick?3:1}));
        p.dot(A.x(xx),A.y(yy),{color:C.purple,r:7});
        const Q=panel(p,.61,.95,-.5,5.5,0,4,'Reported loss on each test outcome','six outcomes, in lesson order');
        support.forEach(([x,y],i)=>{const v=s.leak?0:(x-y)**2; p.rect(Q.x(i-.32),Q.y(0),Q.x(i+.32)-Q.x(i-.32),Q.y(v)-Q.y(0),{color:C.purple,fill:C.purple});p.dot(Q.x(i),Q.y(v),{color:C.purple,r:3});});
        p.line(Q.x(-.5),Q.y(2),Q.x(5.5),Q.y(2),{color:C.yellow,dash:[4,4]});
      } else if (phase===6) {
        const A=panel(p,.08,.95,-2,6,0,1,'Clipped normalized loss, target y = 1','raw prediction: −2 to 6');
        const f=v=>(MathX.clamp(v,0,4)-1)**2/16;
        p.path(MathX.linspace(-2,6,160).map(v=>[A.x(v),A.y(f(v))]),{color:C.blue,width:3});
        p.dot(A.x(s.raw),A.y(f(s.raw)),{color:C.yellow,r:6});
      } else {
        const A=panel(p,.08,.95,60,2952,0,.3,'Hoeffding band around a fixed displayed mean','fresh row count n: 60 to 2952');
        const ns=MathX.linspace(60,2952,180), lower=n=>Math.max(0,center-radius(n)), upper=n=>Math.min(1,center+radius(n));
        p.path(ns.map(n=>[A.x(n),A.y(upper(n))]).concat(ns.slice().reverse().map(n=>[A.x(n),A.y(lower(n))])),{close:true,fill:C.blue,fillAlpha:.2,width:0});
        [lower,upper].forEach(f=>p.path(ns.map(n=>[A.x(n),A.y(f(n))]),{color:C.blue}));
        p.line(A.x(60),A.y(center),A.x(2952),A.y(center),{color:C.dim,dash:[4,4]});
        const n=MathX.clamp(Math.round(s.n),60,2952);
        p.line(A.x(n),A.y(lower(n)),A.x(n),A.y(upper(n)),{color:C.yellow,width:3}); p.dot(A.x(n),A.y(center),{color:C.yellow});
      }
    },
    readouts: [
      { label:'constant c; training SSE',value:s=>Viz.fmt(s.c,6)+'; '+Viz.fmt(costs(s.c,false),6) },
      { label:'training absolute error',value:s=>costs(s.c,true),digits:6 },
      { label:'validation MSE: constant; line',value:()=>rules.map(f=>Viz.fmt(mse(f,validation),6)).join('; ') },
      { label:'chosen constant: test MSE',value:s=>s.revealTest?Viz.fmt(mse(rules[0],test),6):'shown in step 5' },
      { label:'one-row example: mean report; true risk',value:s=>(s.leak?'0':'2')+'; 2' },
      { label:'clip(raw,0,4); loss / 16 for y = 1',value:s=>Viz.fmt(MathX.clamp(s.raw,0,4),6)+'; '+Viz.fmt((MathX.clamp(s.raw,0,4)-1)**2/16,6) },
      { label:'n; Hoeffding radius (δ = 0.05)',value:s=>MathX.clamp(Math.round(s.n),60,2952)+'; '+Viz.fmt(radius(s.n),7) },
      { label:'fixed center; clipped interval',value:s=>Viz.fmt(center,7)+'; ['+Viz.fmt(Math.max(0,center-radius(s.n)),7)+', '+Viz.fmt(center+radius(s.n),7)+']' }
    ],
    steps: [
      { title:'What can one constant learn?',see:'The teal dots are the hand rows (0,1), (1,2), (2,2). Which constant prediction makes their total squared error smallest?',say:'I fit the constant using only the training targets.',enter(api){start(api,{});} },
      { title:'The mean is the bottom of the parabola',see:'The blue constant moves to the mean 5/3, while orange squares show its squared errors. The blue parabola is their sum, and the yellow dot ends at SSE = 0.666667. Square sides use the target scale in both directions.',say:'the mean minimizes the sum of squared errors.',enter(api){start(api,{phase:1},{c:mean});} },
      { title:'Change the loss, change the fit',see:'The blue curve now adds absolute errors; orange segments replace squares. Its lowest point is the median 2, not the squared-loss mean. The targets stay fixed.',say:'a median minimizes absolute error.',enter(api){start(api,{phase:2,abs:true,c:mean},{c:2});} },
      { title:'Give row identities different jobs',see:'This is the separate eight-row split from the lesson. Teal dots are training rows, orange rings are validation rows, and purple rings are test rows; concentric marks retain repeated values with different identities. Fitting reads teal, selection reads orange, and the final report reads purple.',say:'training fits, validation chooses, and the test set reports.',enter(api){start(api,{phase:3});} },
      { title:'Choose, freeze, then report',see:'The blue constant and grey dashed line were fitted on the teal rows of this split. Orange validation bars select the constant; the purple bar then reports that frozen rule on test once. The test result cannot change the winner.',say:'the selected rule is frozen before its test score is opened.',enter(api){start(api,{phase:4,revealTest:true});} },
      { title:'Letting test choose breaks the report',see:'In this separate example, the rules x and x + 2 each have true risk 2, the yellow level. Purple bars enumerate their possible one-row test reports; the blue line is the rule used for the selected outcome. Switch on test selection: every reported loss becomes 0 although the chosen rule still has risk 2.',say:'the minimum test score is a biased report of the selected rule.',enter(api){start(api,{phase:5});} },
      { title:'Bound the loss before using a bound',see:'The blue curve clips a finite raw prediction to [0,4] and divides its squared error by 16. With target y = 1, the yellow dot moves from raw 6 to raw −2. For every target in [0,4], this normalized loss lies in [0,1].',say:'the target range and the clipped prediction together bound the loss.',enter(api){start(api,{phase:6},{raw:-2});} },
      { title:'More fresh rows narrow the band',see:'The blue band is the fixed displayed mean plus or minus √(ln(40)/(2n)), clipped to [0,1]; the yellow segment moves from n = 738 to n = 2952. Its radius halves; the displayed center stays fixed to isolate the effect of n. Coverage is at least 95 percent for a predictor fixed before iid test rows, not for a rule chosen on those rows.',say:'for a fixed predictor and independent test rows, the Hoeffding radius shrinks as one over the square root of n.',enter(api){start(api,{phase:7},{n:2952});} }
    ],
    controls: [
      {key:'c',label:'constant c on the three hand rows',min:.5,max:2.5,step:.01,change(api){api.set({phase:api.state.abs?2:1});}},
      {key:'abs',label:'use absolute loss on hand rows',type:'check',change(api){api.set({phase:api.state.abs?2:1});}},
      {key:'leak',label:'let the one-row test choose',type:'check',change(api){api.set({phase:5});}},
      {key:'outcome',label:'one-row test outcome index',min:0,max:5,step:1,change(api){api.set({phase:5});}},
      {key:'raw',label:'raw prediction for target y = 1',min:-2,max:6,step:.1,change(api){api.set({phase:6});}},
      {key:'n',label:'fresh test rows n (center held fixed)',min:60,max:2952,step:1,change(api){api.set({phase:7});}}
    ],
    predict: [
      {q:'For targets 1,2,2, what constant minimizes squared error?',answer:mean,tol:.0005,digits:6,explain:'The training mean is (1+2+2)/3 = 5/3.',reveal(api){api.goto(1);}},
      {q:'Under the six equally likely outcomes, test selection between x and x + 2 reports loss 0. Each rule has true risk 2. What is reported loss minus true risk?',answer:-2,tol:.005,digits:0,explain:'For every outcome, one candidate has loss 0. The report minus risk is 0 − 2 = −2.',reveal(api){start(api,{phase:5,leak:true});}}
    ]
  });
})();
