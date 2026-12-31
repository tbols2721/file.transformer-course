/* Pure geometry. Lengths are cm; areas cm²; angles inside calculations are radians. */
const CircleMath = (() => {
  const TAU = 2 * Math.PI;
  const rad = degrees => degrees * Math.PI / 180;
  const deg = radians => radians * 180 / Math.PI;
  const wrap = angle => ((angle % TAU) + TAU) % TAU;
  const point = (h,k,r,theta) => ({x:h+r*Math.cos(theta),y:k+r*Math.sin(theta)});
  const measure = (h,k,r,x,y) => {
    const dx=x-h,dy=y-k,distance=Math.hypot(dx,dy),gap=distance-r;
    const tolerance=1e-9*Math.max(1,r,distance);
    return {dx,dy,distance,gap,tolerance,classification:Math.abs(gap)<=tolerance?'near boundary':gap<0?'inside disk':'outside disk',diameter:2*r,angle:distance===0?null:Math.atan2(dy,dx)};
  };
  const rim = (r,theta,n) => ({circumference:TAU*r,signedArc:r*theta,distance:Math.abs(r*theta),turns:theta/TAU,position:wrap(theta),inner:2*n*r*Math.sin(Math.PI/n),outer:2*n*r*Math.tan(Math.PI/n),ratio:r===0?null:Math.PI});
  const disk = (r,alpha,n) => {
    const area=Math.PI*r*r,sector=r*r*alpha/2,arc=r*alpha;
    return {area,sector,arc,perimeter:r===0||alpha===0?0:alpha===TAU?TAU*r:2*r+arc,perimeterKind:r===0||alpha===0?'degenerate: no enclosed region':alpha===TAU?'full disk: only the rim':'sector: two radii and an arc',triangleApprox:n*r*r*Math.sin(TAU/n)/2};
  };
  const projection = (h,k,r,theta) => ({...point(h,k,r,theta),dx:r*Math.cos(theta),dy:r*Math.sin(theta),cos:Math.cos(theta),sin:Math.sin(theta),ratiosDefined:r>0,identity:Math.cos(theta)**2+Math.sin(theta)**2});
  const motion = (h,k,r,theta0,omega,t) => {const theta=theta0+omega*t;return {theta,...point(h,k,r,theta),amplitude:r,period:omega===0?null:TAU/Math.abs(omega),frequency:Math.abs(omega)/TAU,stationary:omega===0||r===0};};
  const cut = (h,k,r,theta,beta,d) => {
    const p=point(h,k,r,theta),q=point(h,k,r,theta+beta);
    const chord=2*r*Math.sin(beta/2),midpointDistance=r*Math.cos(beta/2);
    let count,contacts=[],tangentLength=null;
    if(r===0) count=null;
    else if(d<r) count=0;
    else {count=d===r?1:2;const gamma=Math.acos(r/d);contacts=[point(h,k,r,gamma)];if(count===2)contacts.push(point(h,k,r,-gamma));tangentLength=Math.sqrt((d-r)*(d+r));}
    return {p,q,chord,midpointDistance,count,contacts,tangentLength,tangentDirection:[-Math.sin(theta),Math.cos(theta)],external:{x:h+d,y:k}};
  };
  // Preserve winding while dragging across the ±π branch cut.
  const unwrapNear = (previous,newWrapped) => previous + Math.atan2(Math.sin(newWrapped-previous),Math.cos(newWrapped-previous));
  const valid = (value,min,max) => Number.isFinite(value)&&value>=min&&value<=max&&(value===0||Math.abs(value)>=1e-8);
  return {TAU,rad,deg,wrap,point,measure,rim,disk,projection,motion,cut,unwrapNear,valid};
})();
if(typeof module!=='undefined') module.exports=CircleMath;
