// @entry Bundle the mz-3d-viewer SDK and the CFD scene for a static HTTP server.
// Pass a built SDK checkout (pnpm install && pnpm build:pkg).
import {copyFile, cp} from 'node:fs/promises';
import {resolve, dirname, join} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const skill = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const sdk = resolve(process.argv[2] || join(skill, '../../../../mz-3d-viewer'));
const {build} = await import(pathToFileURL(join(sdk,'node_modules/vite/dist/node/index.js')));
const outDir = join(skill, 'web/vendor/mz-3d-viewer');
await build({
  configFile:false, root:sdk, publicDir:false,
  resolve:{alias:[
    // The SDK package exports Stage, while its app owns the native navigation cube.
    {find:'mz-3d-viewer/nav-cube', replacement:join(sdk,'src/ui/navCube.ts')},
    {find:/^mz-3d-viewer$/, replacement:join(sdk,'dist-lib/index.js')},
    {find:/^three\/webgpu$/, replacement:join(sdk,'node_modules/three/build/three.webgpu.js')}
  ]},
  build:{outDir,emptyOutDir:true,minify:true,target:'es2022',sourcemap:false,
    lib:{entry:join(skill,'web/viewer/volume-scene.js'),formats:['es'],fileName:()=>'scene.js'}},
});
await copyFile(join(sdk,'LICENSE'),join(outDir,'LICENSE.mz-3d-viewer'));
await copyFile(join(sdk,'dist-lib/LICENSE.three.txt'),join(outDir,'LICENSE.three.txt'));
await cp(join(sdk,'dist-lib/licenses'),join(outDir,'licenses'),{recursive:true});
