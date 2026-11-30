import {
  Fn,
  Loop,
  color,
  float,
  luminance,
  mix,
  pass,
  renderOutput,
  screenCoordinate,
  screenSize,
  texture,
  uniform,
  vec2,
  vec4,
} from 'three/tsl'
import {
  AgXToneMapping,
  CanvasTexture,
  ClampToEdgeWrapping,
  LinearFilter,
  MeshBasicNodeMaterial,
  NearestFilter,
  NoColorSpace,
  NoToneMapping,
  QuadMesh,
  RenderTarget,
  SRGBColorSpace,
  Vector2,
} from 'three/webgpu'
import { uLightPosition } from './light.js'

// Dark to bright. The first step is a space.
const RAMP = ' .:-=+*#%@'
const RAMP_COUNT = RAMP.length
// Stratified taps across the cell. One luminance for the whole cell, so this
// runs once per cell rather than once per pixel.
const SAMPLES_X = 5
const SAMPLES_Y = 7
// Atlas cell matches the 10×18 desktop cell, with padding so linear filtering
// can't bleed into the next glyph.
const GLYPH_W = 80
const GLYPH_H = 144
const GLYPH_PAD = 4
const ATLAS_W = GLYPH_W * RAMP_COUNT
const ATLAS_H = GLYPH_H
const INSET_U = GLYPH_PAD / ATLAS_W
const INSET_V = GLYPH_PAD / ATLAS_H
// The point light sits about a unit off the wall. Its bright core is ~0.7
// world units across, ~0.18 of the view height. Distance is in screen heights.
const CORE_INNER = 0.025
const CORE_OUTER = 0.18

const BG = color('#050507')
const CREAM = color('#f3ece1')
const AMBER = color('#ffcb8f')

const frameSize = new Vector2()

async function loadAsciiFont() {
  const medium = '500 64px "IBM Plex Mono"'
  const regular = '400 64px "IBM Plex Mono"'
  try {
    let faces = await document.fonts.load(medium)
    if (faces.length === 0) {
      await document.fonts.ready
      faces = await document.fonts.load(medium)
    }
    await document.fonts.load(regular)
  } catch {
    // The atlas still builds. The canvas font falls back to monospace.
  }
}

function buildGlyphAtlas() {
  const canvas = document.createElement('canvas')
  canvas.width = ATLAS_W
  canvas.height = ATLAS_H
  const context = canvas.getContext('2d')
  context.clearRect(0, 0, canvas.width, canvas.height)
  context.fillStyle = '#ffffff'
  context.textAlign = 'center'
  context.textBaseline = 'alphabetic'

  const family = '"IBM Plex Mono", ui-monospace, monospace'
  const fitW = GLYPH_W - GLYPH_PAD * 2
  const fitH = GLYPH_H - GLYPH_PAD * 2
  let size = fitH
  const widest = () => {
    context.font = `500 ${size}px ${family}`
    let width = 0
    for (const ch of RAMP) {
      if (ch === ' ') continue
      width = Math.max(width, context.measureText(ch).width)
    }
    return width
  }
  const width = widest()
  if (width > fitW) size *= fitW / width
  context.font = `500 ${size}px ${family}`

  const metrics = context.measureText('M')
  const ascent = metrics.fontBoundingBoxAscent || size * 0.8
  const descent = metrics.fontBoundingBoxDescent || size * 0.2
  const baseline = (GLYPH_H + ascent - descent) / 2

  for (let i = 0; i < RAMP_COUNT; i++) {
    const ch = RAMP[i]
    if (ch === ' ') continue
    context.fillText(ch, (i + 0.5) * GLYPH_W, baseline)
  }

  const atlas = new CanvasTexture(canvas)
  atlas.colorSpace = NoColorSpace
  atlas.magFilter = LinearFilter
  atlas.minFilter = LinearFilter
  atlas.generateMipmaps = false
  atlas.wrapS = ClampToEdgeWrapping
  atlas.wrapT = ClampToEdgeWrapping
  atlas.premultiplyAlpha = false
  atlas.needsUpdate = true
  return atlas
}

function bareMaterial(fragmentNode, name) {
  const material = new MeshBasicNodeMaterial()
  material.name = name
  material.fog = false
  material.depthTest = false
  material.depthWrite = false
  material.fragmentNode = fragmentNode
  return material
}

// Same relit scene as the other tabs, then one cell-luminance pass and one
// fullscreen glyph pass. Only Seth.txt calls render().
export async function createAscii(scene, camera) {
  await loadAsciiFont()

  const atlas = texture(buildGlyphAtlas())
  const uCellSize = uniform(new Vector2(20, 36))
  const uFrameSize = uniform(new Vector2(1, 1))
  const uCellCount = uniform(new Vector2(1, 1))
  const uViewHalf = uniform(new Vector2(1, 1))

  // samples: 0 — the cell grid is coarser than MSAA, and a plain target is
  // what the luminance pass samples.
  const scenePass = pass(scene, camera, { samples: 0 })
  const sceneColor = scenePass.getTextureNode()

  const cellTarget = new RenderTarget(1, 1, {
    depthBuffer: false,
    stencilBuffer: false,
    magFilter: NearestFilter,
    minFilter: NearestFilter,
    generateMipmaps: false,
    colorSpace: NoColorSpace,
  })
  const cellColor = texture(cellTarget.texture)

  const cellLuminance = Fn(() => {
    // This pass renders one pixel per cell, so the fragment coordinate is the cell index.
    const cellIndex = screenCoordinate.floor()
    const origin = cellIndex.mul(uCellSize)
    const sum = float(0).toVar()

    Loop(SAMPLES_Y, SAMPLES_X, ({ i, j }) => {
      const tap = origin.add(
        uCellSize.mul(
          vec2(float(j).add(0.5).div(SAMPLES_X), float(i).add(0.5).div(SAMPLES_Y)),
        ),
      )
      // Same transform as the on-screen frame (AgX, then sRGB). Luminance of the
      // linear HDR color sits under the first ramp step on this night photo.
      // renderOutput is a vec4; its alpha is 1, and luminance() would fold that in.
      const display = renderOutput(
        sceneColor.sample(tap.div(uFrameSize).clamp(0, 1)).rgb,
        AgXToneMapping,
        SRGBColorSpace,
      )
      sum.addAssign(luminance(display.rgb))
    })

    const lum = sum.div(SAMPLES_X * SAMPLES_Y).clamp(0, 1)
    return vec4(lum, lum, lum, 1)
  })()

  const glyphs = Fn(() => {
    const frag = screenCoordinate
    const cellIndex = frag.div(uCellSize).floor().max(0).min(uCellCount.sub(1))
    const local = frag.sub(cellIndex.mul(uCellSize)).div(uCellSize).clamp(0, 1)
    const lum = cellColor.sample(cellIndex.add(0.5).div(uCellCount)).r.clamp(0, 1)

    const index = lum.mul(RAMP_COUNT).floor().min(RAMP_COUNT - 1)
    const u0 = index.div(RAMP_COUNT)
    // Atlas v=0 is the bottom of the glyph (canvas textures are stored that way).
    const glyphUv = vec2(
      mix(u0.add(INSET_U), u0.add(1 / RAMP_COUNT).sub(INSET_U), local.x),
      mix(float(1 - INSET_V), float(INSET_V), local.y),
    )
    const coverage = atlas.sample(glyphUv).a

    const aspect = screenSize.x.div(screenSize.y)
    const cellUv = cellIndex.add(0.5).mul(uCellSize).div(screenSize)
    // screenUV is y-down; world +y is up.
    const lightUv = vec2(
      uLightPosition.x.div(uViewHalf.x).mul(0.5).add(0.5),
      float(0.5).sub(uLightPosition.y.div(uViewHalf.y).mul(0.5)),
    )
    const dist = cellUv.sub(lightUv).mul(vec2(aspect, 1)).length()
    const warm = dist.smoothstep(CORE_INNER, CORE_OUTER).oneMinus()

    const glyph = mix(CREAM, AMBER, warm)
    const ink = coverage.mul(mix(0.35, 1, lum))
    const rgb = mix(BG, glyph, ink)
    // 1px scanline, 4% black, every 3rd framebuffer row.
    const scan = frag.y.floor().mod(3).lessThan(0.5)
    return vec4(rgb.mul(scan.select(0.96, 1)), 1)
  })()

  const downsample = new QuadMesh(bareMaterial(cellLuminance, 'ascii-cells'))
  const overlay = new QuadMesh(bareMaterial(glyphs, 'ascii-glyphs'))

  return {
    render(renderer, viewCamera) {
      const pr = renderer.getPixelRatio()
      const narrow = innerWidth < 600
      const cellW = (narrow ? 7 : 10) * pr
      const cellH = (narrow ? 12 : 18) * pr
      renderer.getDrawingBufferSize(frameSize)
      if (frameSize.x < 1 || frameSize.y < 1 || viewCamera.right === 0 || viewCamera.top === 0) return

      const cols = Math.max(1, Math.ceil(frameSize.x / cellW))
      const rows = Math.max(1, Math.ceil(frameSize.y / cellH))
      uCellSize.value.set(cellW, cellH)
      uFrameSize.value.set(frameSize.x, frameSize.y)
      uCellCount.value.set(cols, rows)
      uViewHalf.value.set(viewCamera.right, viewCamera.top)
      if (cellTarget.width !== cols || cellTarget.height !== rows) cellTarget.setSize(cols, rows)

      const previousTone = renderer.toneMapping
      const previousTarget = renderer.getRenderTarget()
      try {
        renderer.setRenderTarget(cellTarget)
        downsample.render(renderer)
        renderer.setRenderTarget(null)
        // AgX would re-grade the cream and amber. sRGB conversion still runs,
        // so the hex colors land as specified.
        renderer.toneMapping = NoToneMapping
        overlay.render(renderer)
      } finally {
        renderer.setRenderTarget(previousTarget)
        renderer.toneMapping = previousTone
      }
    },
  }
}
