import {
  NDArray,
  asNDArray,
  withInputBuffer,
  readOutputArray,
  readOutputArrayList,
  toVecDouble,
  translateWasmError,
} from '../ndarray.js';
import { AnyTypedArray, SlimCVWasmModule } from '../types.js';

type ArrayLikeInput = NDArray | AnyTypedArray | Uint8ClampedArray | any[];

function resolveShape2D(shape: number[] | NDArray | AnyTypedArray | null | undefined): [boolean, number, number] {
  if (shape === null || shape === undefined) {
    return [false, 0, 0];
  }
  const arr = Array.isArray(shape) ? shape : Array.from(asNDArray(shape).data as any, Number);
  if (arr.length < 2) {
    throw new Error('shape must have at least 2 dimensions');
  }
  return [true, Number(arr[0]), Number(arr[1])];
}

function makeRng(seed: number | null | undefined): {
  integers(low: number, high?: number): number;
  uniform(low: number, high: number): number;
} {
  let state = seed === null || seed === undefined
    ? (Math.floor(Math.random() * 0xffffffff) >>> 0)
    : (Math.trunc(seed) >>> 0);
  const nextU32 = (): number => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
  const nextFloat = (): number => {
    const a = nextU32() >>> 5;
    const b = nextU32() >>> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
  };
  return {
    integers(low: number, high?: number): number {
      const lo = high === undefined ? 0 : low;
      const hi = high === undefined ? low : high;
      if (hi <= lo) {
        throw new Error(`low >= high (${lo} >= ${hi})`);
      }
      return lo + Math.floor(nextFloat() * (hi - lo));
    },
    uniform(low: number, high: number): number {
      return low + nextFloat() * (high - low);
    },
  };
}

export function createDrawModule(mod: SlimCVWasmModule) {
  function line(r0: number, c0: number, r1: number, c1: number): [NDArray, NDArray] {
    try {
      const vec = mod.draw_line(r0, c0, r1, c1);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function line_aa(r0: number, c0: number, r1: number, c1: number): [NDArray, NDArray, NDArray] {
    try {
      const vec = mod.draw_line_aa(r0, c0, r1, c1);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function line_nd(
    start: ArrayLikeInput | number,
    stop: ArrayLikeInput | number,
    endpointOrOpts: boolean | { endpoint?: boolean; integer?: boolean } = false,
    integerArg = true,
  ): NDArray[] {
    let endpoint = false;
    let integer = integerArg;
    if (typeof endpointOrOpts === 'object' && endpointOrOpts !== null) {
      endpoint = endpointOrOpts.endpoint ?? false;
      integer = endpointOrOpts.integer ?? true;
    } else {
      endpoint = Boolean(endpointOrOpts);
    }
    const s0 = typeof start === 'number' ? new NDArray(new Float64Array([start]), [], 'float64') : asNDArray(start);
    const s1 = typeof stop === 'number' ? new NDArray(new Float64Array([stop]), [], 'float64') : asNDArray(stop);
    try {
      return withInputBuffer(mod, s0, (p0, dt0, sh0) =>
        withInputBuffer(mod, s1, (p1, dt1, sh1) => {
          const vec = mod.draw_line_nd(p0, dt0, sh0, p1, dt1, sh1, endpoint, integer);
          return readOutputArrayList(mod, vec);
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function circle_perimeter(
    r: number,
    c: number,
    radius: number,
    method: 'bresenham' | 'andres' = 'bresenham',
    shape: number[] | NDArray | AnyTypedArray | null = null,
  ): [NDArray, NDArray] {
    let methodCode: number;
    if (method === 'bresenham') methodCode = 0;
    else if (method === 'andres') methodCode = 1;
    else throw new Error(`Wrong method: ${String(method)}`);
    const [hasShape, shH, shW] = resolveShape2D(shape);
    try {
      const vec = mod.draw_circle_perimeter(r, c, radius, methodCode, hasShape, shH, shW);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function circle_perimeter_aa(
    r: number,
    c: number,
    radius: number,
    shape: number[] | NDArray | AnyTypedArray | null = null,
  ): [NDArray, NDArray, NDArray] {
    const [hasShape, shH, shW] = resolveShape2D(shape);
    const isIntShape = !hasShape || (Number.isInteger(shH) && Number.isInteger(shW));
    try {
      const vec = mod.draw_circle_perimeter_aa(
        r,
        c,
        radius,
        hasShape && isIntShape,
        isIntShape ? shH : 0,
        isIntShape ? shW : 0,
      );
      const out = readOutputArrayList(mod, vec);
      if (hasShape && !isIntShape) {
        const rr = out[0].data as Int32Array;
        const cc = out[1].data as Int32Array;
        const ww = out[2].data as Float64Array;
        const keptIdx: number[] = [];
        for (let i = 0; i < rr.length; ++i) {
          if (rr[i] >= 0 && rr[i] < shH && cc[i] >= 0 && cc[i] < shW) {
            keptIdx.push(i);
          }
        }
        const n = keptIdx.length;
        const rOut = new Int32Array(n);
        const cOut = new Int32Array(n);
        const wOut = new Float64Array(n);
        for (let i = 0; i < n; ++i) {
          const idx = keptIdx[i];
          rOut[i] = rr[idx];
          cOut[i] = cc[idx];
          wOut[i] = ww[idx];
        }
        return [
          new NDArray(rOut, [n], out[0].dtype),
          new NDArray(cOut, [n], out[1].dtype),
          new NDArray(wOut, [n], 'float64'),
        ];
      }
      return [out[0], out[1], out[2]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function bezier_curve(
    r0: number,
    c0: number,
    r1: number,
    c1: number,
    r2: number,
    c2: number,
    weight: number,
    shape: number[] | NDArray | AnyTypedArray | null = null,
  ): [NDArray, NDArray] {
    const [hasShape, shH, shW] = resolveShape2D(shape);
    try {
      const vec = mod.draw_bezier_curve(r0, c0, r1, c1, r2, c2, weight, hasShape, shH, shW);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ellipse_perimeter(
    r: number,
    c: number,
    r_radius: number,
    c_radius: number,
    orientation = 0,
    shape: number[] | NDArray | AnyTypedArray | null = null,
  ): [NDArray, NDArray] {
    const [hasShape, shH, shW] = resolveShape2D(shape);
    try {
      const vec = mod.draw_ellipse_perimeter(r, c, r_radius, c_radius, orientation, hasShape, shH, shW);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ellipse(
    r: number,
    c: number,
    r_radius: number,
    c_radius: number,
    shape: number[] | NDArray | AnyTypedArray | null = null,
    rotation = 0.0,
  ): [NDArray, NDArray] {
    const [hasShape, shH, shW] = resolveShape2D(shape);
    try {
      const vec = mod.draw_ellipse(r, c, r_radius, c_radius, hasShape, shH, shW, rotation);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function disk(
    center: [number, number] | number[],
    radius: number,
    shapeOrOpts: number[] | NDArray | AnyTypedArray | { shape?: number[] | NDArray | AnyTypedArray | null } | null = null,
  ): [NDArray, NDArray] {
    const shape = (shapeOrOpts && !Array.isArray(shapeOrOpts) && !(shapeOrOpts instanceof NDArray) && !ArrayBuffer.isView(shapeOrOpts))
      ? (shapeOrOpts.shape ?? null)
      : (shapeOrOpts as number[] | NDArray | AnyTypedArray | null);
    return ellipse(center[0], center[1], radius, radius, shape, 0.0);
  }

  function rectangle(
    start: number[],
    end: number[] | null = null,
    extent: number[] | null = null,
    shape: number[] | null = null,
  ): NDArray[] {
    if (end === null && extent === null) {
      throw new Error('Either `end` or `extent` must be given.');
    }
    if (end !== null && extent !== null) {
      throw new Error('Cannot provide both `end` and `extent`.');
    }
    const nDim = start.length;
    const resolvedEnd = extent !== null
      ? start.map((v, i) => v + extent[i])
      : (end as number[]);
    const topLeft = new Array<number>(nDim);
    const bottomRight = new Array<number>(nDim);
    for (let i = 0; i < nDim; ++i) {
      let tl = Math.round(Math.min(start[i], resolvedEnd[i]));
      let br = Math.round(Math.max(start[i], resolvedEnd[i]));
      if (extent === null) {
        br += 1;
      }
      if (shape !== null) {
        br = Math.min(shape[i], br);
        tl = Math.max(0, tl);
      }
      topLeft[i] = tl;
      bottomRight[i] = br;
    }
    const vTl = toVecDouble(mod, topLeft);
    const vBr = toVecDouble(mod, bottomRight);
    try {
      const vec = mod.draw_rectangle(vTl, vBr);
      return readOutputArrayList(mod, vec);
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vTl.delete();
      vBr.delete();
    }
  }

  function polygon(
    r: ArrayLikeInput,
    c: ArrayLikeInput,
    shape: number[] | NDArray | AnyTypedArray | null = null,
  ): [NDArray, NDArray] {
    const [hasShape, shH, shW] = resolveShape2D(shape);
    try {
      return withInputBuffer(mod, r, (rp, rdt, rsh) =>
        withInputBuffer(mod, c, (cp, cdt, csh) => {
          const vec = mod.draw_polygon(rp, rdt, rsh, cp, cdt, csh, hasShape, shH, shW);
          const out = readOutputArrayList(mod, vec);
          return [out[0], out[1]];
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function polygon2mask(image_shape: [number, number] | number[], polygonCoords: ArrayLikeInput): NDArray {
    if (image_shape.length < 2) {
      throw new Error('image_shape must have at least 2 entries');
    }
    try {
      return withInputBuffer(mod, polygonCoords, (pp, pdt, psh) =>
        readOutputArray(mod, mod.draw_polygon2mask(image_shape[0], image_shape[1], pp, pdt, psh)),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function polygon_perimeter(
    r: ArrayLikeInput,
    c: ArrayLikeInput,
    shape: number[] | NDArray | AnyTypedArray | null = null,
    clip = false,
  ): [NDArray, NDArray] {
    const [hasShape, shH, shW] = resolveShape2D(shape);
    if (clip && !hasShape) {
      throw new Error('Must specify clipping shape');
    }
    try {
      return withInputBuffer(mod, r, (rp, rdt, rsh) =>
        withInputBuffer(mod, c, (cp, cdt, csh) => {
          const vec = mod.draw_polygon_perimeter(rp, rdt, rsh, cp, cdt, csh, hasShape, shH, shW, clip);
          const out = readOutputArrayList(mod, vec);
          return [out[0], out[1]];
        }),
      );
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function rectangle_perimeter(
    start: number[],
    end: number[] | null = null,
    extent: number[] | null = null,
    shape: number[] | NDArray | AnyTypedArray | null = null,
    clip = false,
  ): [NDArray, NDArray] {
    if (end === null && extent === null) {
      throw new Error('Either `end` or `extent` must be given.');
    }
    if (end !== null && extent !== null) {
      throw new Error('Cannot provide both `end` and `extent`.');
    }
    const [hasShape, shH, shW] = resolveShape2D(shape);
    if (clip && !hasShape) {
      throw new Error('Must specify clipping shape');
    }
    const vStart = toVecDouble(mod, start);
    const vSecond = toVecDouble(mod, extent !== null ? extent : (end as number[]));
    try {
      const vec = mod.draw_rectangle_perimeter(vStart, vSecond, end === null, hasShape, shH, shW, clip);
      const out = readOutputArrayList(mod, vec);
      return [out[0], out[1]];
    } catch (err) {
      throw translateWasmError(mod, err);
    } finally {
      vStart.delete();
      vSecond.delete();
    }
  }

  function ellipsoid(
    a: number,
    b: number,
    c: number,
    spacing: [number, number, number] | number[] = [1.0, 1.0, 1.0],
    levelset = false,
  ): NDArray {
    if (spacing.length !== 3) {
      throw new Error(`operands could not be broadcast together with shapes (3,) (${spacing.length},)`);
    }
    try {
      return readOutputArray(mod, mod.draw_ellipsoid(a, b, c, spacing[0], spacing[1], spacing[2], levelset));
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function ellipsoid_stats(a: number, b: number, c: number): [number, number] {
    try {
      const vec = mod.draw_ellipsoid_stats(a, b, c);
      try {
        return [vec.get(0), vec.get(1)];
      } finally {
        vec.delete();
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function set_color(
    image: NDArray | AnyTypedArray,
    coords: [ArrayLikeInput, ArrayLikeInput],
    color: number | ArrayLikeInput,
    alpha: number | ArrayLikeInput = 1,
  ): void {
    const imgArr = asNDArray(image);
    const [rr, cc] = coords;
    const colorArr = typeof color === 'number'
      ? new NDArray(new Float64Array([color]), [1], 'float64')
      : asNDArray(color);
    const alphaArr = typeof alpha === 'number'
      ? new NDArray(new Float64Array([alpha]), [1], 'float64')
      : asNDArray(alpha);
    try {
      const updated = withInputBuffer(mod, imgArr, (ip, idt, ish) =>
        withInputBuffer(mod, rr, (rp, rdt, rsh) =>
          withInputBuffer(mod, cc, (cp, cdt, csh) =>
            withInputBuffer(mod, colorArr, (colp, coldt, colsh) =>
              withInputBuffer(mod, alphaArr, (ap, adt, ash) =>
                readOutputArray(mod, mod.draw_set_color(
                  ip, idt, ish,
                  rp, rdt, rsh,
                  cp, cdt, csh,
                  colp, coldt, colsh,
                  ap, adt, ash,
                )),
              ),
            ),
          ),
        ),
      );
      if (image instanceof NDArray) {
        (image.data as any).set(updated.data);
      } else if (ArrayBuffer.isView(image)) {
        (image as any).set(updated.data);
      }
    } catch (err) {
      throw translateWasmError(mod, err);
    }
  }

  function random_shapes(
    image_shape: [number, number],
    max_shapes: number,
    min_shapes = 1,
    min_size = 2,
    max_size: number | null = null,
    num_channels = 3,
    shape: 'rectangle' | 'circle' | 'triangle' | 'ellipse' | null = null,
    intensity_range: [number, number] | Array<[number, number]> | null = null,
    allow_overlap = false,
    num_trials = 100,
    rng: number | { integers(lo: number, hi?: number): number; uniform(lo: number, hi: number): number } | null = null,
    channelAxisOrOpts: number | null | { channel_axis?: number | null } = -1,
  ): [NDArray, Array<[string, [[number, number], [number, number]]]>] {
    const channel_axis = (typeof channelAxisOrOpts === 'object' && channelAxisOrOpts !== null)
      ? (channelAxisOrOpts.channel_axis === undefined ? -1 : channelAxisOrOpts.channel_axis)
      : channelAxisOrOpts;
    const [height, width] = image_shape;
    if (min_size > height || min_size > width) {
      throw new Error('Minimum dimension must be less than ncols and nrows');
    }
    const channels = channel_axis === null ? 1 : num_channels;
    const hi = max_size || Math.max(height, width);

    let ranges: Array<[number, number]>;
    if (intensity_range === null) {
      ranges = [[0, 254]];
    } else if (typeof intensity_range[0] === 'number') {
      ranges = [intensity_range as [number, number]];
    } else {
      ranges = intensity_range as Array<[number, number]>;
    }
    for (const [lo, high] of ranges) {
      if (lo < 0 || lo > 255 || high < 0 || high > 255) {
        throw new Error('Intensity range must lie within (0, 255) interval');
      }
    }
    if (ranges.length === 1 && channels > 1) {
      ranges = Array.from({ length: channels }, () => ranges[0]);
    }

    const generator = typeof rng === 'object' && rng !== null ? rng : makeRng(rng as number | null);
    let image = new NDArray(new Uint8Array(height * width * channels).fill(255), [height, width, channels], 'uint8');
    let occupied = new NDArray(new Uint8Array(height * width), [height, width], 'uint8');
    const labels: Array<[string, [[number, number], [number, number]]]> = [];

    const count = generator.integers(min_shapes, max_shapes + 1);
    const colors: Uint8Array[] = Array.from({ length: count }, () => new Uint8Array(channels));
    for (let ch = 0; ch < channels; ++ch) {
      const [lo, high] = ranges[ch];
      for (let i = 0; i < count; ++i) {
        colors[i][ch] = generator.integers(lo, high + 1);
      }
    }

    const genRectangle = (row: number, column: number) => {
      const dx = min_size + generator.integers(Math.max(1, Math.min(height - row, hi) - min_size)) - 1;
      const dy = min_size + generator.integers(Math.max(1, Math.min(width - column, hi) - min_size)) - 1;
      let pts: [NDArray, NDArray];
      if (dx && dy) {
        const rr = new Int32Array((dx + 1) * (dy + 1));
        const cc = new Int32Array((dx + 1) * (dy + 1));
        let k = 0;
        for (let r = row; r <= row + dx; ++r) {
          for (let c = column; c <= column + dy; ++c) {
            rr[k] = r;
            cc[k] = c;
            ++k;
          }
        }
        pts = [new NDArray(rr, [k], 'int32'), new NDArray(cc, [k], 'int32')];
      } else {
        pts = polygon([row, row + dx, row + dx, row], [column, column, column + dy, column + dy]);
      }
      const box: [[number, number], [number, number]] = [[row, row + dx + 1], [column, column + dy + 1]];
      return { pts, label: ['rectangle', box] as [string, [[number, number], [number, number]]] };
    };

    const genCircle = (row: number, column: number) => {
      if (min_size === 1 || hi === 1) {
        throw new Error('size must be > 1 for circles');
      }
      const minimum = Math.floor(min_size / 2);
      const available = Math.min(column, width - column, row, height - row, Math.floor(hi / 2)) - minimum;
      if (available < 0) {
        return null; // ArithmeticError equivalent -> retry
      }
      const radius = Math.trunc(minimum + generator.integers(Math.max(1, available)));
      const [rr0, cc0] = disk([0, 0], radius);
      const rr = new Int32Array(rr0.size);
      const cc = new Int32Array(cc0.size);
      for (let i = 0; i < rr0.size; ++i) {
        rr[i] = (rr0.data as any)[i] + row;
        cc[i] = (cc0.data as any)[i] + column;
      }
      const box: [[number, number], [number, number]] = [
        [row - radius + 1, row + radius],
        [column - radius + 1, column + radius],
      ];
      return {
        pts: [new NDArray(rr, [rr.length], 'int32'), new NDArray(cc, [cc.length], 'int32')] as [NDArray, NDArray],
        label: ['circle', box] as [string, [[number, number], [number, number]]],
      };
    };

    const triangleRise = Math.sqrt(3 / 4.0);
    const genTriangle = (row: number, column: number) => {
      if (min_size === 1 || hi === 1) {
        throw new Error('dimension must be > 1 for triangles');
      }
      const available = Math.min(width - column, row, hi) - min_size;
      const side = min_size + generator.integers(Math.max(1, available)) - 1;
      const rise = Math.trunc(Math.ceil(triangleRise * side));
      const pts = polygon([row, row - rise, row], [column, column + Math.floor(side / 2), column + side]);
      const box: [[number, number], [number, number]] = [[row - rise, row + 1], [column, column + side + 1]];
      return { pts, label: ['triangle', box] as [string, [[number, number], [number, number]]] };
    };

    const genEllipse = (row: number, column: number) => {
      if (min_size === 1 || hi === 1) {
        throw new Error('size must be > 1 for ellipses');
      }
      const minimum = min_size / 2.0;
      const available = Math.min(column, width - column, row, height - row, hi / 2.0);
      if (available < minimum) {
        return null;
      }
      const rowRadius = generator.uniform(minimum, available + 1);
      const colRadius = generator.uniform(minimum, available + 1);
      const rotation = generator.uniform(-Math.PI, Math.PI);
      const [rr, cc] = ellipse(row, column, rowRadius, colRadius, [height, width], rotation);
      const rData = rr.data as Int32Array;
      const cData = cc.data as Int32Array;
      let minR = rData[0], maxR = rData[0], minC = cData[0], maxC = cData[0];
      for (let i = 1; i < rData.length; ++i) {
        if (rData[i] < minR) minR = rData[i];
        if (rData[i] > maxR) maxR = rData[i];
        if (cData[i] < minC) minC = cData[i];
        if (cData[i] > maxC) maxC = cData[i];
      }
      const box: [[number, number], [number, number]] = [[minR, maxR + 1], [minC, maxC + 1]];
      return { pts: [rr, cc] as [NDArray, NDArray], label: ['ellipse', box] as [string, [[number, number], [number, number]]] };
    };

    const generators = {
      rectangle: genRectangle,
      circle: genCircle,
      triangle: genTriangle,
      ellipse: genEllipse,
    };
    const choices = [genRectangle, genCircle, genTriangle, genEllipse];
    const fixedGen = count && shape !== null ? generators[shape] : null;
    const rowLimit = Math.max(1, height - min_size);
    const colLimit = Math.max(1, width - min_size);

    for (let index = 0; index < count; ++index) {
      const placeShape = fixedGen ?? choices[generator.integers(choices.length)];
      for (let trial = 0; trial < num_trials; ++trial) {
        const column = generator.integers(colLimit);
        const row = generator.integers(rowLimit);
        const generated = placeShape(row, column);
        if (!generated) continue;
        const [rr, cc] = generated.pts;
        const painted = withInputBuffer(mod, image, (ip, idt, ish) =>
          withInputBuffer(mod, occupied, (op, odt, osh) =>
            withInputBuffer(mod, rr, (rp, rdt, rsh) =>
              withInputBuffer(mod, cc, (cp, cdt, csh) =>
                withInputBuffer(mod, colors[index], (colp, coldt, colsh) =>
                  readOutputArrayList(
                    mod,
                    mod.draw_random_shapes_paint(
                      ip, idt, ish,
                      op, odt, osh,
                      rp, rdt, rsh,
                      cp, cdt, csh,
                      colp, coldt, colsh,
                      allow_overlap,
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        if (painted.length === 2) {
          image = painted[0];
          occupied = painted[1];
          labels.push(generated.label);
          break;
        }
      }
    }

    if (channel_axis === null) {
      image = image.reshape(height, width);
    } else if (channel_axis !== -1 && channel_axis !== 2) {
      image = image.moveaxis(-1, channel_axis);
    }
    return [image, labels];
  }

  return {
    bezier_curve,
    circle_perimeter,
    circle_perimeter_aa,
    disk,
    ellipse,
    ellipse_perimeter,
    ellipsoid,
    ellipsoid_stats,
    line,
    line_aa,
    line_nd,
    polygon,
    polygon2mask,
    polygon_perimeter,
    random_shapes,
    rectangle,
    rectangle_perimeter,
    set_color,
  };
}
