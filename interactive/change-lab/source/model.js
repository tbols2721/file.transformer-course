/* Pure calculations. Ordered pairs always mean (x, y). */
const MathLab = (() => {
  const square = (x,h) => ({x,h,old:x*x,nextX:x+h,next:(x+h)*(x+h),delta:h*(2*x+h),slope:h===0?null:2*x+h,derivative:2*x});
  const corner = (h) => ({x:0,h,old:0,nextX:h,next:Math.abs(h),delta:Math.abs(h),slope:h===0?null:Math.sign(h),derivative:null});
  const partial = (x,y,dx,dy) => {const old=x*x+3*y,predicted=2*x*dx+3*dy,actual=predicted+dx*dx;return {x,y,dx,dy,old,nextX:x+dx,nextY:y+dy,next:old+actual,gradient:[2*x,3],predicted,actual,error:dx*dx};};
  const loss = (x,y) => (x*x+y*y)/2;
  const lossUnderflow = (x,y,value=loss(x,y)) => (x!==0||y!==0)&&value===0;
  const step = (x,y,rate) => {const nx=(1-rate)*x,ny=(1-rate)*y,oldLoss=loss(x,y),newLoss=loss(nx,ny);return {x,y,rate,gradient:[x,y],movement:[-rate*x,-rate*y],nextX:nx,nextY:ny,oldLoss,newLoss,oldLossUnderflow:lossUnderflow(x,y,oldLoss),newLossUnderflow:lossUnderflow(nx,ny,newLoss)};};
  return {square,corner,partial,loss,lossUnderflow,step};
})();
if (typeof module !== 'undefined') module.exports = MathLab;
