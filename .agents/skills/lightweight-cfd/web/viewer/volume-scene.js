// @entry Draw accepted CFD cells and animated passive tracers in the project model viewer.
import { createModelViewer } from 'mz-3d-viewer';
import * as THREE from 'three/webgpu';

export async function createVolumeScene(canvas, {cameraDirection = [.32,-.74,1.12]} = {}) {
  const viewer = await createModelViewer(canvas, { background: 0x12272e, edges: false });
  const stage = viewer.stage;
  stage.setGridVisible(false);
  const group = new THREE.Group();
  stage.scene.add(group);
  const layers = {};
  let dimensions, sliceGridKey, gridLines, cellEdges=null;
  function coord(axis,x){
    const edge=cellEdges?.[axis];
    if(!edge)return x;
    const i=Math.min(edge.length-2,Math.max(0,Math.floor(x)));
    return edge[i]+(x-i)*(edge[i+1]-edge[i]);
  }
  function vertex(buffer,k,p){for(let a=0;a<3;a++)buffer[k+a]=coord(a,p[a]);}
  const tint = new THREE.Color();
  const rgb = new Map();
  function linearColor(css) {
    if (!rgb.has(css)) rgb.set(css, tint.setStyle(css).toArray());
    return rgb.get(css);
  }
  function layer(name, items) {
    const old = layers[name];
    if (old?.items === items) return;
    if (old) {
      group.remove(old.mesh);
      old.mesh.geometry.dispose();
      old.mesh.material.dispose();
    }
    const corners = [0,1,2,0,2,3];
    const positions = new Float32Array(items.length * corners.length * 3);
    const colors = new Float32Array(positions.length);
    let offset = 0;
    for (const item of items) {
      const rgba = linearColor(item.fill);
      for (const j of corners) {
        vertex(positions,offset,item.pts[j]);
        colors.set(rgba, offset);
        offset += 3;
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const mesh = new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({vertexColors:true, side:THREE.DoubleSide,
      transparent:name==='slice', opacity:name==='slice'?.91:1, depthWrite:name!=='slice'}));
    group.add(mesh);
    layers[name] = {items, mesh};
  }

  // Each tracer has one instanced head and two fading line segments. Reuse the
  // uploaded buffers across animation frames, field updates and solver modes.
  let heads, trails, headRadius;
  function updateParticles(cloud, colorAtCell, visible) {
    const radius=coord(0,dimensions[0])*(cellEdges ? .00065 : .00165);
    if (!heads) {
      heads = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(radius,0),
        new THREE.MeshBasicMaterial(),cloud.count);
      heads.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      heads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3*cloud.count),3).setUsage(THREE.DynamicDrawUsage);
      const path = new THREE.BufferGeometry();
      path.setAttribute('position',new THREE.BufferAttribute(new Float32Array(12*cloud.count),3).setUsage(THREE.DynamicDrawUsage));
      path.setAttribute('color',new THREE.BufferAttribute(new Float32Array(16*cloud.count),4).setUsage(THREE.DynamicDrawUsage));
      trails=new THREE.LineSegments(path,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,depthWrite:false}));
      heads.frustumCulled=trails.frustumCulled=false;
      group.add(heads,trails);
      headRadius=radius;
    } else if (radius!==headRadius) {
      heads.geometry.dispose();heads.geometry=new THREE.IcosahedronGeometry(radius,0);headRadius=radius;
    }
    heads.visible=trails.visible=visible;
    if(visible){
      const positions=trails.geometry.attributes.position, colors=trails.geometry.attributes.color;
      const [nx,ny]=dimensions, {positions:xyz,previous,tails}=cloud;
      for(let i=0;i<cloud.count;i++){
        const j=3*i, x=xyz[j], y=xyz[j+1], z=xyz[j+2];
        const color=linearColor(colorAtCell(Math.floor(x)+nx*(Math.floor(y)+ny*Math.floor(z)),i));
        const matrix=heads.instanceMatrix.array, m=16*i;
        matrix[m+12]=coord(0,x);matrix[m+13]=coord(1,y);matrix[m+14]=coord(2,z);
        heads.instanceColor.setXYZ(i,...color);
        const v=4*i;
        positions.setXYZ(v,coord(0,tails[j]),coord(1,tails[j+1]),coord(2,tails[j+2]));
        positions.setXYZ(v+1,coord(0,previous[j]),coord(1,previous[j+1]),coord(2,previous[j+2]));
        positions.setXYZ(v+2,coord(0,previous[j]),coord(1,previous[j+1]),coord(2,previous[j+2]));
        positions.setXYZ(v+3,coord(0,x),coord(1,y),coord(2,z));
        colors.setXYZW(v,...color,.08);colors.setXYZW(v+1,...color,.50);
        colors.setXYZW(v+2,...color,.50);colors.setXYZW(v+3,...color,.94);
      }
      positions.needsUpdate=colors.needsUpdate=true;
      heads.instanceMatrix.needsUpdate=heads.instanceColor.needsUpdate=true;
    }
    // The bundled mz-3d-viewer Stage schedules an on-demand draw here.
    stage.invalidate();
  }
  let streamMesh,streamData,streamPalette;
  function streamlines(data,colorAtCell,palette){
    if(!data){if(streamMesh)streamMesh.visible=false;return;}
    if(streamData!==data || streamPalette!==palette){
      if(streamMesh){group.remove(streamMesh);streamMesh.geometry.dispose();streamMesh.material.dispose();}
      const pos=new Float32Array(data.length*6),colors=new Float32Array(pos.length);
      for(let i=0;i<data.length;i++){
        const item=data[i],rgb=linearColor(colorAtCell(item.cell));
        vertex(pos,6*i,item.pts[0]);vertex(pos,6*i+3,item.pts[1]);
        colors.set(rgb,6*i);colors.set(rgb,6*i+3);
      }
      const geo=new THREE.BufferGeometry();
      geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
      geo.setAttribute('color',new THREE.BufferAttribute(colors,3));
      streamMesh=new THREE.LineSegments(geo,new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.68,depthWrite:false}));
      group.add(streamMesh);streamData=data;streamPalette=palette;
    }
    streamMesh.visible=data.length>0;
  }
  function reset() {
    if (!dimensions) return;
    const direction = new THREE.Vector3(...cameraDirection).normalize();
    const aspect = canvas.clientWidth / Math.max(1,canvas.clientHeight);
    const heightFactor=cellEdges ? 1 : Math.max(1,1.55*dimensions[1]/dimensions[0]);
    const distance = Math.max(.96, 1.67 / aspect)*heightFactor;
    const target=new THREE.Vector3();
    if(cellEdges){
      const length=cellEdges[0].at(-1);
      target.set(2.95/length-.5,(.24-cellEdges[1].at(-1)/2)/length,0);
      direction.set(.28,.48,1.15).normalize();
    }
    const position = direction.multiplyScalar(distance*(cellEdges ? .37 : 1)).add(target);
    const camera = stage.camera.clone();
    camera.position.copy(position);
    camera.up.set(0,1,0);
    camera.lookAt(target);
    stage.restoreCameraView({...stage.captureCameraView(),projection:'perspective',controller:'orbit',
      target,position,rotation:camera.quaternion,up:camera.up,zoom:1,near:.005,far:12});
  }
  function display({dim,edges,body,cut,sliceKey,visible,sliceOpacity=.91}) {
    cellEdges=edges;
    if (dimensions !== dim) {
      if (!dimensions || dimensions.some((n,i)=>n!==dim[i])) {
        const world=dim.map((v,a)=>coord(a,v));
        group.scale.setScalar(1 / world[0]);
        group.position.fromArray(world.map(v=>-.5*v/world[0]));
        const box = new THREE.BoxGeometry(...world);
        const edges = new THREE.EdgesGeometry(box); box.dispose();
        if(layers.box){
          group.remove(layers.box);layers.box.geometry.dispose();layers.box.material.dispose();
        }
        const wire = new THREE.LineSegments(edges,new THREE.LineBasicMaterial({color:0x54747b}));
        wire.position.fromArray(world.map(v=>v*.5));group.add(wire);layers.box=wire;
        dimensions = dim;
        reset();
      } else dimensions = dim;
    }
    layer('body',body);
    layer('slice',cut);
    layers.slice.mesh.material.opacity=sliceOpacity;
    for(const key of ['slice','body'])layers[key].mesh.visible=visible[key] && layers[key].items.length>0;
    const showGrid=visible.mesh && visible.slice;
    if(showGrid && sliceGridKey!==sliceKey){
      if(gridLines){group.remove(gridLines);gridLines.geometry.dispose();gridLines.material.dispose();}
      const vertices=new Float32Array(cut.length*24);
      let offset=0;
      for(const {pts} of cut){
        for(const corner of [0,1,1,2,2,3,3,0]){
          vertex(vertices,offset,pts[corner]);offset+=3;
        }
      }
      const edges=new THREE.BufferGeometry();
      edges.setAttribute('position',new THREE.BufferAttribute(vertices,3));
      gridLines=new THREE.LineSegments(edges,new THREE.LineBasicMaterial({color:0x193940,transparent:true,opacity:.60,depthWrite:false}));
      gridLines.renderOrder=2;group.add(gridLines);sliceGridKey=sliceKey;
    }
    if(gridLines)gridLines.visible=showGrid;
    stage.invalidate();
  }
  return {display,streamlines,updateParticles,reset};
}
