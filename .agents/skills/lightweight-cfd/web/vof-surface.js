// @entry Interpolate accepted cell fractions to nodes and contour alpha = 0.5.
// The display surface is independent of the PLIC plane used for transport.
const offsets=[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]];
const tetrahedra=[[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]];
const faces=[[0,3,7,4],[1,2,6,5],[0,1,5,4],[3,2,6,7],[0,1,2,3],[4,5,6,7]];
const shifts=[[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]];
const waterColors=['#58a6c4','#85c9d6','#62afcb','#97d4da'];
const bubbleColors=['#c46c2c','#e09348','#f8bb68','#ffdb97'];

// Six-neighbour gas connectivity on the display nodes, used only for surface colouring.
function topGasNodes(nodes,nx,ny,nz){
  const reachable=new Uint8Array(nodes.length), queue=new Int32Array(nodes.length);
  const sx=nx+1, sz=sx*(ny+1);
  let front=0,end=0;
  function visit(i){if(!reachable[i] && nodes[i]<.5){reachable[i]=1;queue[end++]=i;}}
  for(let z=0;z<=nz;z++)for(let x=0;x<=nx;x++)visit(x+sx*ny+sz*z);
  while(front<end){
    const i=queue[front++], x=i%sx, y=Math.floor(i/sx)%(ny+1), z=Math.floor(i/sz);
    if(x>0)visit(i-1);if(x<nx)visit(i+1);
    if(y>0)visit(i-sx);if(y<ny)visit(i+sx);
    if(z>0)visit(i-sz);if(z<nz)visit(i+sz);
  }
  return reachable;
}
function between(p,q,a,b){const t=(.5-a)/(b-a);return p.map((x,k)=>x+(q[k]-x)*t);}
function waterTriangle(mesh,p,q,r,colors=waterColors){
  const ax=q[0]-p[0],ay=q[1]-p[1],az=q[2]-p[2],bx=r[0]-p[0],by=r[1]-p[1],bz=r[2]-p[2];
  const dx=ay*bz-az*by,dy=az*bx-ax*bz,dz=ax*by-ay*bx;
  const f=Math.abs(dy)/(Math.hypot(dx,dy,dz)||1);
  mesh.push({pts:[p,q,r,r],fill:colors[Math.min(3,Math.floor(f*4))]});
}
function solidPaint(cfg,x,y,z,side) {
  if (!cfg.vehicle) return ['#a68c72','#d4b79a','#816f65','#ead4b3','#aa917d','#c4a58b'][side];
  const v=cfg.vehicle, r=v.tire_radius_m;
  const outboard=Math.abs(z-v.center_z_m)>=.5*(v.track_m-v.tire_width_m);
  const dx=Math.min(...v.axles_x_m.map(a=>Math.abs(x-a)));
  const radial=Math.hypot(dx,y-r);
  if(outboard && radial<=r) return radial<.53*r && side>=4 ? '#96a5b0' : '#39454b';
  const wheelbase=v.axles_x_m[1]-v.axles_x_m[0];
  const along=(x-v.axles_x_m[0])/wheelbase;
  const pillar=Math.abs(along-.55)<.025 && Math.abs(z-v.center_z_m)>.33*v.track_m;
  if(y>2.65*r && y<4.15*r && !pillar) return '#304e62';
  return ['#ad5b37','#9b5033','#884933','#f1ad79','#d48153','#db895b'][side];
}
export function volumeMesh(cfg,data,quantity,layer,traceWater=false){
  const [nx,ny,nz]=cfg.grid,n=nx*ny*nz,h=cfg.size_m.map((v,k)=>v/cfg.grid[k]);
  const wet=(x,y,z)=>x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz&&data[4*n+4*(x+nx*(y+ny*z))+1]===0;
  const wetCell=(i)=>data[4*n+4*i+1]===0;
  const nodeIndex=(x,y,z)=>x+(nx+1)*(y+(ny+1)*z);
  const nodes=new Float32Array((nx+1)*(ny+1)*(nz+1));
  const mesh=[],cut=[];
  const degasSurface=!!cfg.entrainment && quantity==='surface';
  const sliced=['pressure','alpha','gas','speed'].includes(quantity);
  let wetArea=0;
  const waterLayer=traceWater || degasSurface ? cut : mesh;
  if(quantity==='surface'){
    for(let z=0;z<=nz;z++)for(let y=0;y<=ny;y++)for(let x=0;x<=nx;x++){
      let total=0,count=0;
      for(let k=z-1;k<=z;k++)for(let j=y-1;j<=y;j++)for(let i=x-1;i<=x;i++){
        if(wet(i,j,k)){total+=data[4*(i+nx*(j+ny*k))+3];count++;}
      }
      nodes[nodeIndex(x,y,z)]=total/(count||1);
    }
  }
  const headspace=degasSurface?topGasNodes(nodes,nx,ny,nz):null;
  const at=(x,y,z)=>4*(x+nx*(y+ny*z));
  function scalar(x,y,z){
    const i=at(x,y,z);
    if(quantity==='pressure')return data[4*n+i];
    if(quantity==='alpha')return data[i+3];
    if(quantity==='gas')return 1-data[i+3];
    const left= x>0?data[at(x-1,y,z)]:cfg.periodic_xz?data[at(nx-1,y,z)]:0;
    const bottom=y>0?data[at(x,y-1,z)+1]:0;
    const back=z>0?data[at(x,y,z-1)+2]:cfg.periodic_xz?data[at(x,y,nz-1)+2]:0;
    return .5*Math.hypot(data[i]+left,data[i+1]+bottom,data[i+2]+back);
  }
  let min=Infinity,max=-Infinity;
  if(sliced){
    for(let y=0;y<ny;y++)for(let x=0;x<nx;x++)if(wet(x,y,layer)){
      const v=scalar(x,y,layer);min=Math.min(min,v);max=Math.max(max,v);
    }
    if(quantity==='alpha'||quantity==='gas'){min=0;max=1;}
  }
  for(let z=0;z<nz;z++)for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
    const index=x+nx*(y+ny*z);
    const solid=!wetCell(index);
    if(!solid && (quantity==='contact' || (sliced && z!==layer)))continue;
    const boundary=x===0||y===0||z===0||x===nx-1||y===ny-1||z===nz-1;
    let v;
    if(!solid && quantity==='surface'){
      v=offsets.map(d=>nodes[nodeIndex(x+d[0],y+d[1],z+d[2])]);
      if(Math.max(...v)<.5 || (!boundary && Math.min(...v)>=.5))continue;
    }
    const p=offsets.map(d=>[(x+d[0])*h[0],(y+d[1])*h[1],(z+d[2])*h[2]]);
    if(solid){
      for(let j=0;j<6;j++){
        const [dx,dy,dz]=shifts[j], i=x+dx, row=y+dy, k=z+dz;
        if(!wet(i,row,k))continue;
        let fill=solidPaint(cfg,(x+.5)*h[0],(y+.5)*h[1],(z+.5)*h[2],j);
        if(quantity==='contact'){
          const alpha=data[at(i,row,k)+3], axis=j>>1;
          if(alpha>=.5){
            wetArea+=h[(axis+1)%3]*h[(axis+2)%3];
            fill='#268ec8';
          }else if(alpha>=.01)fill='#86cace';
        }
        mesh.push({pts:faces[j].map(w=>p[w]),fill});
      }
      continue;
    }
    if(sliced){
      const value=scalar(x,y,z),t=(value-min)/(max-min||1),j=Math.max(0,Math.min(31,Math.round(t*31)))/31;
      const fill='rgb('+[Math.round(37+198*j),Math.round(89+105*j),Math.round(133-37*j)].join(',')+')';
      cut.push({pts:[[x*h[0],y*h[1],(z+.5)*h[2]],[(x+1)*h[0],y*h[1],(z+.5)*h[2]],[(x+1)*h[0],(y+1)*h[1],(z+.5)*h[2]],[x*h[0],(y+1)*h[1],(z+.5)*h[2]]],fill});continue;
    }
    const edge=(a,b)=>between(p[a],p[b],v[a],v[b]);
    if(Math.min(...v)<.5){
      for(const tet of tetrahedra){
        const ins=tet.filter(i=>v[i]>=.5),out=tet.filter(i=>v[i]<.5);
        if(ins.length===0||out.length===0)continue;
        const pocket=headspace && out.every(i=>{
          const d=offsets[i];return !headspace[nodeIndex(x+d[0],y+d[1],z+d[2])];
        });
        const layer=pocket?mesh:waterLayer,colors=pocket?bubbleColors:waterColors;
        if(ins.length===2){
          const [a,b]=ins,[c,d]=out;
          const ac=edge(a,c),ad=edge(a,d),bc=edge(b,c),bd=edge(b,d);
          waterTriangle(layer,ac,ad,bd,colors);waterTriangle(layer,ac,bd,bc,colors);
        }else{
          const one=ins.length===1?ins:out,three=ins.length===1?out:ins;
          waterTriangle(layer,...three.map(i=>edge(one[0],i)),colors);
        }
      }
    }
    // Close the cutaway at the six physical tank boundaries, clipping its triangles.
    for(let k=0;k<6;k++){
      if(![x===0,x===nx-1,y===0,y===ny-1,z===0,z===nz-1][k])continue;
      const [a,b,c,d]=faces[k];
      for(const tri of [[a,b,c],[a,c,d]]){
        const pts=[];let last=tri.at(-1);
        for(const i of tri){if((v[i]>=.5)!==(v[last]>=.5))pts.push(edge(last,i));if(v[i]>=.5)pts.push(p[i]);last=i;}
        if(pts.length>=3)waterLayer.push({pts:pts.length===3?[...pts,pts[2]]:pts,fill:k===3?'#89c9d5':'#42859e'});
      }
    }
  }
  return {dim:cfg.size_m,body:mesh,cut,sliceKey:quantity+'/'+layer,visible:{body:true,slice:sliced||degasSurface||(quantity==='surface'&&traceWater),mesh:false},sliceOpacity:degasSurface?.14:traceWater&&quantity==='surface'?.22:.91,wetArea,range:[min,max]};
}
