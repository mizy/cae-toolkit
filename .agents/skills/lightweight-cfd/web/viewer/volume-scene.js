// @entry Draw accepted CFD cells and animated passive tracers in the project model viewer.
import { createModelViewer } from 'mz-3d-viewer';
import { createNavCube } from 'mz-3d-viewer/nav-cube';
import * as THREE from 'three/webgpu';

export async function createVolumeScene(canvas, {cameraDirection = [.32,-.74,1.12], navCube} = {}) {
  const viewer = await createModelViewer(canvas, { background: 0x12272e, edges: false });
  const stage = viewer.stage;
  stage.setGridVisible(false);
  if (navCube) createNavCube(stage, navCube);
  const group = new THREE.Group();
  stage.scene.add(group);
  const layers = {};
  let domain, extent;
  const sourceUnit = {label:'Normalized CFD viewport', mmPerUnit:null};
  function registerModel(root, name) {
    return stage.addModel({format:'obj', sourceUnit, root, warnings:[]}, name);
  }
  let surface, surfacePositions, surfaceVisible = false;
  function setSurface(positions) {
    surfacePositions = positions;
    if (domain) registerSurface();
  }
  function registerSurface() {
    if (!surfacePositions) return;
    if (surface) stage.removeModel(surface.id);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(surfacePositions, 3));
    geometry.computeVertexNormals();
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color:0xb6cbd0, roughness:.72, side:THREE.DoubleSide}));
    mesh.position.copy(group.position);
    mesh.scale.copy(group.scale);
    surface = registerModel(mesh, 'CFD surface');
    stage.setActiveMaterial('original');
    stage.setVisible(surface.id, surfaceVisible);
    stage.setActive(domain.id);
  }
  let dimensions, sliceGridKey, gridLines, contourData, contourLines, cellEdges=null;
  function coord(axis,x){
    const edge=cellEdges?.[axis];
    if(!edge)return x;
    const i=Math.min(edge.length-2,Math.max(0,Math.floor(x)));
    return edge[i]+(x-i)*(edge[i+1]-edge[i]);
  }
  function vertex(buffer,k,p){for(let a=0;a<3;a++)buffer[k+a]=coord(a,p[a]);}
  let wallPointData, wallPointLayers = [];
  function drawWallPoints(data, intersectionRadiusM) {
    if (wallPointData === data) return;
    wallPointData = data;
    for (const layer of wallPointLayers) {
      group.remove(layer);
      layer.dispose();
      layer.geometry.dispose();
      layer.material.dispose();
    }
    wallPointLayers = [];
    if (!data) return;
    const layers = [
      {points:data.intersections, physical:false, color:0xffed63, radius:.00076, round:true},
      {points:data.markers, physical:true, color:0xff62d5, radius:.00065, round:false},
    ];
    for (const {points, physical, color, radius, round} of layers) {
      if (!points.length) continue;
      const size = round && intersectionRadiusM ? intersectionRadiusM : extent[0] * radius;
      const geometry = round ? new THREE.SphereGeometry(size, 8, 6) : new THREE.OctahedronGeometry(size);
      const material = new THREE.MeshBasicMaterial({color, depthTest:false, depthWrite:false,
        transparent:true, toneMapped:false});
      const mesh = new THREE.InstancedMesh(geometry, material, points.length);
      const transform = new THREE.Matrix4();
      for (const [index, point] of points.entries()) {
        const [x, y, z] = physical ? point : point.map((value, axis) => coord(axis, value));
        mesh.setMatrixAt(index, transform.makeTranslation(x, y, z));
      }
      mesh.renderOrder = 4;
      group.add(mesh);
      wallPointLayers.push(mesh);
    }
  }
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
    const count = items.reduce((n, {pts}) => n + (pts.length - 2) * 9, 0);
    const positions = new Float32Array(count);
    const colors = new Float32Array(positions.length);
    let offset = 0;
    for (const {pts, fill, fills} of items) {
      const flat = fills ? null : linearColor(fill);
      for (let j=1; j+1<pts.length; j++) for (const i of [0,j,j+1]) {
        vertex(positions,offset,pts[i]);
        colors.set(flat ?? linearColor(fills[i]),offset);
        offset+=3;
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
  function setDomain(dim, edges) {
    cellEdges = edges;
    const nextExtent = dim.map((size, axis) => coord(axis, size));
    const changed = !extent || extent.some((size, axis) =>
      size !== nextExtent[axis] || dimensions[axis] !== dim[axis]);
    dimensions = dim;
    if (!changed) return;
    extent = nextExtent;
    const length = extent[0];
    group.scale.setScalar(1 / length);
    group.position.fromArray(extent.map(size => -.5 * size / length));

    // The rendered domain outline also supplies Stage's framing and near/far bounds.
    const box = new THREE.BoxGeometry(...extent.map(size => size / length));
    const outline = new THREE.EdgesGeometry(box);
    box.dispose();
    if (domain) stage.removeModel(domain.id);
    domain = registerModel(new THREE.LineSegments(outline, new THREE.LineBasicMaterial({color:0x54747b})), 'CFD domain');
    registerSurface();
    reset();
  }
  function display({dim,edges,body,cut,sliceKey,sliceContour,wallPoints,visible,sliceOpacity=.91,intersectionRadiusM}) {
    setDomain(dim, edges);
    layer('body',body);
    layer('slice',cut);
    layers.slice.mesh.material.opacity=sliceOpacity;
    for(const key of ['slice','body'])layers[key].mesh.visible=visible[key] && layers[key].items.length>0;
    surfaceVisible = !!visible.surface;
    if (surface && surface.root.visible !== surfaceVisible) stage.setVisible(surface.id, surfaceVisible);
    const showGrid=visible.mesh && visible.slice;
    if(showGrid && sliceGridKey!==sliceKey){
      if(gridLines){group.remove(gridLines);gridLines.geometry.dispose();gridLines.material.dispose();}
      const count=cut.reduce((n,{pts,gridSides})=>n+(gridSides?gridSides.filter(Boolean).length:pts.length),0);
      const vertices=new Float32Array(count*6);
      let offset=0;
      for(const {pts,gridSides} of cut){
        for(let corner=0;corner<pts.length;corner++){
          if(gridSides&&!gridSides[corner])continue;
          vertex(vertices,offset,pts[corner]);
          vertex(vertices,offset+3,pts[(corner+1)%pts.length]);
          offset+=6;
        }
      }
      const edges=new THREE.BufferGeometry();
      edges.setAttribute('position',new THREE.BufferAttribute(vertices,3));
      gridLines=new THREE.LineSegments(edges,new THREE.LineBasicMaterial({color:0x193940,transparent:true,opacity:.60,depthWrite:false}));
      gridLines.renderOrder=2;group.add(gridLines);sliceGridKey=sliceKey;
    }
    if(gridLines)gridLines.visible=showGrid;
    if(sliceContour!==contourData){
      if(contourLines){
        group.remove(contourLines);contourLines.geometry.dispose();contourLines.material.dispose();contourLines=null;
      }
      if(sliceContour?.length){
        const vertices=new Float32Array(sliceContour.length*6);
        for(let i=0;i<sliceContour.length;i++){
          vertex(vertices,6*i,sliceContour[i][0]);
          vertex(vertices,6*i+3,sliceContour[i][1]);
        }
        const geometry=new THREE.BufferGeometry();
        geometry.setAttribute('position',new THREE.BufferAttribute(vertices,3));
        contourLines=new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color:0x263e46,transparent:true,opacity:.9,depthWrite:false}));
        contourLines.renderOrder=3;group.add(contourLines);
      }
      contourData=sliceContour;
    }
    if(contourLines)contourLines.visible=visible.slice;
    drawWallPoints(wallPoints,intersectionRadiusM);
    stage.invalidate();
  }
  function focusSide(point, viewHeight, direction = [0,0,1]) {
    if (!extent) return;
    const target = new THREE.Vector3(...point).multiplyScalar(group.scale.x).add(group.position);
    stage.setProjection('perspective');
    const camera = stage.camera.clone();
    const distance = viewHeight / (2 * extent[0] * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    camera.position.copy(target).addScaledVector(new THREE.Vector3(...direction).normalize(),distance);
    camera.up.set(0,1,0);
    camera.lookAt(target);
    stage.restoreCameraView({...stage.captureCameraView(),target,position:camera.position,
      rotation:camera.quaternion,up:camera.up,zoom:1});
  }
  function focusSlice(axis, index) {
    if (!extent) return;
    const target = new THREE.Vector3();
    target.setComponent(axis, coord(axis, index) * group.scale.x + group.position.getComponent(axis));
    const camera = stage.camera.clone();
    camera.position.copy(target).setComponent(axis, target.getComponent(axis) + 2);
    camera.up.set(0, axis === 1 ? 0 : 1, axis === 1 ? -1 : 0);
    camera.lookAt(target);
    const width = extent[axis === 0 ? 2 : 0] * group.scale.x;
    const height = extent[axis === 1 ? 2 : 1] * group.scale.x;
    const zoom = 1.76 * Math.min(stage.viewportAspect / width, 1 / height);
    stage.restoreCameraView({...stage.captureCameraView(), projection:'orthographic', target,
      position:camera.position, rotation:camera.quaternion, up:camera.up, zoom, near:.005, far:6});
  }
  return {
    display,streamlines,updateParticles,reset,setSurface,focusSide,focusSlice,
    setBackground: color => { stage.scene.background.set(color); stage.invalidate(); },
    fit: () => stage.fitToActive(true),
    getProjection: () => stage.projectionKind,
    setProjection: projection => stage.setProjection(projection),
    setViewDirection: direction => stage.setViewDirection(direction),
    setStandardView: view => stage.setStandardView(view),
  };
}
