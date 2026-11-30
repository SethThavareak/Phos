import {
  AgXToneMapping,
  Color,
  OrthographicCamera,
  Scene,
  WebGPURenderer,
} from 'three/webgpu'
import { createAscii } from './effect/ascii.js'
import { setupLight, uLightPosition, updateLight } from './effect/light.js'
import { createPlane } from './effect/plane.js'
import { setupTextures } from './effect/textures.js'
import rickyDepth from './textures/hero-depth.webp'
import rickyMap from './textures/hero.webp'
import reggyDepth from './textures/reggy-depth.webp'
import reggyMap from './textures/reggy.webp'
import sethDepth from './textures/seth-depth.webp'
import sethMap from './textures/seth.webp'
import sokhengDepth from './textures/sokheng-depth.webp'
import sokhengMap from './textures/sokheng.webp'
import taxzyDepth from './textures/taxzy-depth.webp'
import taxzyMap from './textures/taxzy.webp'
import zhamptDepth from './textures/zhampt-depth.webp'
import zhamptMap from './textures/zhampt.webp'

const MAX_PIXEL_RATIO = 2
const VIEW_HEIGHT = 4
const FADE_MS = 500 // keep in sync with the canvas transition in style.css
const ASCII_LIGHT_EPSILON = 0.001 // world units; a smaller move skips the Seth.txt pass

const people = {
  ricky: { map: rickyMap, depth: rickyDepth, focusY: 0.5, title: 'Ricky Davan — Product Designer' },
  // focusY 0 pins these to the image's bottom edge: on wide windows only what's above the head gets cropped, never the body.
  // wallDepth: keep in sync with the depth each image was built with in tools/.
  sokheng: { map: sokhengMap, depth: sokhengDepth, focusY: 0, wallDepth: 0.4, title: 'Soeng Sokheng — Software Developer' },
  taxzy: { map: taxzyMap, depth: taxzyDepth, focusY: 0, wallDepth: 0.4, title: 'Taxzy — Founder of ZLI' },
  zhampt: { map: zhamptMap, depth: zhamptDepth, focusY: 0, wallDepth: 0.4, title: 'Zhampt — Husband' },
  reggy: { map: reggyMap, depth: reggyDepth, focusY: 0, wallDepth: 0.4, title: 'Reggy — He likes drinking' },
  // focusX centres him on phones.
  seth: { map: sethMap, depth: sethDepth, focusX: 0.88, focusY: 0, wallDepth: 0.4, title: 'Seth Thavareak' },
  'seth-ascii': { map: sethMap, depth: sethDepth, focusX: 0.88, focusY: 0, wallDepth: 0.4, title: 'Seth Thavareak — Seth.txt' },
}

function showCopy() {
  const hash = location.hash.slice(1)
  const id = Object.hasOwn(people, hash) ? hash : 'ricky'

  document.body.dataset.person = id
  document.title = people[id].title
  for (const element of document.querySelectorAll('[data-for]')) {
    element.hidden = element.dataset.for !== id
  }
  for (const tab of document.querySelectorAll('#tabs a')) {
    tab.ariaCurrent = tab.hash === `#${id}` ? 'page' : null
    if (tab.ariaCurrent) tab.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
  return people[id]
}

// Before the renderer starts, so the tabs still work if it can't.
const person = showCopy()
addEventListener('hashchange', showCopy)

const renderer = new WebGPURenderer({ antialias: true })
renderer.setPixelRatio(Math.min(devicePixelRatio, MAX_PIXEL_RATIO))
renderer.setSize(innerWidth, innerHeight)
renderer.toneMapping = AgXToneMapping

document.getElementById('app').append(renderer.domElement)
renderer.domElement.setAttribute('aria-hidden', 'true')
await renderer.init()

const scene = new Scene()
scene.background = new Color('#000000')

const camera = new OrthographicCamera()
camera.position.set(0, 0, 5)

setupLight(scene)

const plane = createPlane()
scene.add(plane)

// Font load runs alongside the photo decode. The atlas has to exist before the loop.
const [, ascii] = await Promise.all([setupTextures(person), createAscii(scene, camera)])

function onResize() {
  const aspect = innerWidth / innerHeight

  camera.top = VIEW_HEIGHT * 0.5
  camera.bottom = -camera.top
  camera.right = camera.top * aspect
  camera.left = -camera.right
  camera.updateProjectionMatrix()
  plane.scale.set(VIEW_HEIGHT * aspect, VIEW_HEIGHT, 1)
}

onResize()

addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight)
  onResize()
})

// Bumped on tab changes and when a photo finishes loading, so Seth.txt draws
// even if the light itself hasn't moved.
let asciiEpoch = 0
let renderedEpoch = -1
let renderedKey = ''
const renderedLight = { x: 0, y: 0, z: 0 }

function asciiFrameKey() {
  const narrow = innerWidth < 600 ? 'n' : 'w'
  return `${renderer.domElement.width}x${renderer.domElement.height}:${renderer.getPixelRatio()}:${narrow}`
}

renderer.setAnimationLoop((time) => {
  updateLight(time, camera)

  if (document.body.dataset.person !== 'seth-ascii') {
    renderer.render(scene, camera)
    return
  }

  const key = asciiFrameKey()
  const { x, y, z } = uLightPosition.value
  const dx = x - renderedLight.x
  const dy = y - renderedLight.y
  const dz = z - renderedLight.z
  const still = dx * dx + dy * dy + dz * dz < ASCII_LIGHT_EPSILON * ASCII_LIGHT_EPSILON
  if (still && key === renderedKey && asciiEpoch === renderedEpoch) return

  ascii.render(renderer, camera)
  renderedLight.x = x
  renderedLight.y = y
  renderedLight.z = z
  renderedKey = key
  renderedEpoch = asciiEpoch
})

document.body.classList.add('ready')

addEventListener('hashchange', async () => {
  asciiEpoch++
  const next = people[document.body.dataset.person]
  document.body.classList.remove('ready')
  await Promise.all([
    setupTextures(next),
    new Promise((resolve) => setTimeout(resolve, FADE_MS)),
  ])
  // The photo on the plane just changed. Seth.txt must draw that frame even if the light is parked.
  asciiEpoch++
  if (next === people[document.body.dataset.person]) {
    document.body.classList.add('ready')
  }
})
