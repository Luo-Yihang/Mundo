const $=s=>document.querySelector(s);
try {
 // the page is one file: its data and the three.js modules are embedded, so it opens from disk
 const bundle=JSON.parse($('#bundle').textContent),module=text=>URL.createObjectURL(new Blob([text],{type:'text/javascript'}));
 const three=module(bundle.three),THREE=await import(three);
 const {OrbitControls}=await import(module(bundle.orbit.replace("from 'three'",`from '${three}'`)));
 const data=bundle.viewer,parts=bundle.geometry,cloud=bundle.points;
 const up=new THREE.Vector3(...data.up).normalize(),palette=['#58b9ee','#ef936d','#a591ef','#72cbb0','#e6bd65','#e98bac','#85aedf','#aec976'];
 const identity=p=>p.semantic_id||p.object_id,objects=parts.filter(p=>p.layer==='objects');
 const ids=[...new Set(objects.map(identity))];
 const colors=new Map(ids.map((id,i)=>[id,new THREE.Color(palette[i%palette.length]).offsetHSL(Math.floor(i/palette.length)*.035,0,0)]));
 const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.outputColorSpace=THREE.SRGBColorSpace;$('#cloud-canvas').append(renderer.domElement);
 const scene=new THREE.Scene();scene.background=new THREE.Color('#101925');
 const camera=new THREE.PerspectiveCamera(50,1,.01,1000);camera.up.copy(up);
 const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;orbit.dampingFactor=.12;
 // objects are outlined boxes; walls, floor and ceiling are translucent surfaces, shown on request
 const boxes=[],boxGroup=new THREE.Group(),structure={wall:new THREE.Group(),floor:new THREE.Group(),ceiling:new THREE.Group()},tint={wall:'#9caec2',floor:'#91a4b5',ceiling:'#a9a0ba'};
 scene.add(boxGroup,...Object.values(structure));
 for(const p of parts){let g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(p.vertices.flat(),3));g.setIndex(p.faces.flat());g=g.toNonIndexed();
  const object=p.layer==='objects',base=object?colors.get(identity(p)):new THREE.Color(tint[p.layer]);
  const m=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:base,transparent:true,opacity:object?.035:.2,depthWrite:false,side:THREE.DoubleSide}));m.userData={...p,base};
  m.add(new THREE.LineSegments(new THREE.EdgesGeometry(g,25),new THREE.LineBasicMaterial({color:base,depthTest:!object,transparent:true,opacity:.95})));
  if(object){boxGroup.add(m);boxes.push(m)}else structure[p.layer].add(m)
 }
 const pg=new THREE.BufferGeometry();pg.setAttribute('position',new THREE.Float32BufferAttribute(cloud.positions,3));
 const linear=new Float32Array(cloud.colors.length),c=new THREE.Color();for(let i=0;i<linear.length;i+=3){c.setRGB(cloud.colors[i],cloud.colors[i+1],cloud.colors[i+2],THREE.SRGBColorSpace);linear.set([c.r,c.g,c.b],i)}pg.setAttribute('color',new THREE.BufferAttribute(linear,3));
 const sprite=document.createElement('canvas');sprite.width=sprite.height=32;const ctx=sprite.getContext('2d');ctx.fillStyle='white';ctx.beginPath();ctx.arc(16,16,15,0,Math.PI*2);ctx.fill();
 const pointMaterial=new THREE.PointsMaterial({size:2.5,sizeAttenuation:false,vertexColors:true,map:new THREE.CanvasTexture(sprite),alphaTest:.5});
 scene.add(new THREE.Points(pg,pointMaterial));
 // the cutaway hides the points above most of the scene's height, so an interior is seen from above
 const heights=[];for(let i=0;i<cloud.positions.length;i+=3)heights.push(cloud.positions[i]*up.x+cloud.positions[i+1]*up.y+cloud.positions[i+2]*up.z);heights.sort((a,b)=>a-b);
 const bottom=heights[Math.floor(heights.length*.02)]??0,top=heights[Math.floor(heights.length*.98)]??3;
 const clip=new THREE.Plane(up.clone().negate(),bottom+(top-bottom)*.88);renderer.localClippingEnabled=true;
 const bounds=new THREE.Box3();for(const m of boxes)bounds.expandByObject(m);if(bounds.isEmpty())bounds.set(new THREE.Vector3(-1,-1,-1),new THREE.Vector3(1,1,1));
 const center=bounds.getCenter(new THREE.Vector3()),radius=Math.max(bounds.getSize(new THREE.Vector3()).length()*.65,1);
 let selectedId=null;
 function resize(){const v=$('#cloud-host');renderer.setSize(v.clientWidth,v.clientHeight,false);camera.aspect=v.clientWidth/v.clientHeight;camera.updateProjectionMatrix()}
 function mark(i){document.querySelectorAll('#frames button').forEach(b=>b.classList.toggle('active',+b.dataset.frame===i))}
 function frameView(i){const f=data.frames[i];new THREE.Matrix4().set(...f.camera_matrix.flat()).decompose(camera.position,camera.quaternion,camera.scale);camera.up.copy(up);camera.fov=THREE.MathUtils.radToDeg(2*Math.atan(f.height/(2*f.K[1][1])));orbit.target.copy(camera.position).add(new THREE.Vector3(0,0,-1).applyQuaternion(camera.quaternion).multiplyScalar(Math.min(radius,3)));camera.updateProjectionMatrix();orbit.update();mark(i)}
 function overview(){camera.fov=50;camera.up.copy(up);const dir=new THREE.Vector3(1,-1,0);dir.addScaledVector(up,-dir.dot(up));if(dir.length()<.01)dir.set(0,0,1);dir.normalize().addScaledVector(up,.9).normalize();camera.position.copy(center).addScaledVector(dir,radius*1.8);orbit.target.copy(center);camera.updateProjectionMatrix();orbit.update();mark(-1)}
 function selectObject(id){selectedId=id||null;for(const m of boxes){const active=identity(m.userData)===selectedId;m.material.color.copy(active?new THREE.Color('#fff0a8'):m.userData.base);m.material.opacity=active?.22:.035;m.children[0].material.color.copy(active?new THREE.Color('#fff7c6'):m.userData.base);m.children[0].material.opacity=selectedId&&!active?.28:.95;m.children[0].renderOrder=active?10:0}$('#objects').value=id||'';const p=objects.find(p=>identity(p)===selectedId);$('#selection').hidden=!p;if(p)$('#selection').textContent=`${p.semantic_label||p.label} · ${p.category}`}
 for(const id of ids){const p=objects.find(p=>identity(p)===id);$('#objects').append(new Option(p.semantic_label||p.label,id))}
 $('#status').textContent=`${data.frames.length} context views · ${ids.length} objects`;
 for(const [i,f] of data.frames.entries()){const b=document.createElement('button');b.dataset.frame=i;b.innerHTML=`<img loading="lazy" alt="Context view ${f.frame}"><span>${f.frame}</span>`;b.querySelector('img').src=f.image;b.onclick=()=>frameView(i);$('#frames').append(b)}
 let start;renderer.domElement.addEventListener('pointerdown',e=>{start=[e.clientX,e.clientY]});
 renderer.domElement.addEventListener('pointerup',e=>{if(!start||Math.hypot(e.clientX-start[0],e.clientY-start[1])>5||!boxGroup.visible)return;const r=renderer.domElement.getBoundingClientRect(),ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1),camera);const hit=ray.intersectObjects(boxes,false)[0];selectObject(hit?identity(hit.object.userData):null)});
 $('#objects').onchange=e=>selectObject(e.target.value);
 // a toggle button applies its state when the page opens and on every click
 function toggle(id,apply){const pressed=()=>$(id).getAttribute('aria-pressed')==='true';apply(pressed());$(id).onclick=()=>{$(id).setAttribute('aria-pressed',String(!pressed()));apply(pressed())}}
 if(data.open_air)$('#cutaway').setAttribute('aria-pressed','false');
 toggle('#boxes',v=>{boxGroup.visible=v});toggle('#cutaway',v=>{pointMaterial.clippingPlanes=v?[clip]:[];pointMaterial.needsUpdate=true});
 for(const layer of Object.keys(structure)){$('#'+layer).hidden=!structure[layer].children.length;toggle('#'+layer,v=>{structure[layer].visible=v})}
 $('#point-size').oninput=e=>pointMaterial.size=+e.target.value;$('#reset').onclick=overview;
 new ResizeObserver(resize).observe($('#cloud-host'));resize();overview();
 renderer.setAnimationLoop(()=>{orbit.update();renderer.render(scene,camera)});
 document.documentElement.dataset.ready='true';
} catch(error){$('#status').textContent=`Unable to load scene: ${error.message}`;console.error(error)}
