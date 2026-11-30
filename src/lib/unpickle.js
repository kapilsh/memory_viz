// A minimal pickle reader, enough for PyTorch memory snapshots.
//
// `torch.cuda.memory._dump_snapshot()` writes `pickle.dump(snapshot, f)`, and a
// snapshot is nothing but dicts, lists, tuples, strings, ints, floats and bools.
// So we do not need a general unpickler -- no GLOBAL, no REDUCE, no object
// construction, and therefore none of the code-execution surface that makes
// unpickling untrusted files dangerous. Anything outside that value subset
// raises instead of being interpreted, which is what keeps opening a stranger's
// snapshot in a browser tab a safe thing to do.
//
// Opcodes observed in real snapshots (protocol 4) are all covered; the rest of
// protocol 2-5's value opcodes are implemented too so that snapshots from other
// torch versions, or a future default protocol, do not fall over.

const OP = {
  MARK: 0x28, // (
  EMPTY_TUPLE: 0x29, // )
  STOP: 0x2e, // .
  BINFLOAT: 0x47, // G
  BININT: 0x4a, // J
  BININT1: 0x4b, // K
  NONE: 0x4e, // N
  BININT2: 0x4d, // M
  BINUNICODE: 0x58, // X
  EMPTY_LIST: 0x5d, // ]
  APPEND: 0x61, // a
  BUILD: 0x62, // b
  GLOBAL: 0x63, // c
  REDUCE: 0x52, // R
  DICT: 0x64, // d
  APPENDS: 0x65, // e
  BINGET: 0x68, // h
  LONG_BINGET: 0x6a, // j
  LIST: 0x6c, // l
  OBJ: 0x6f, // o
  BINPUT: 0x71, // q
  LONG_BINPUT: 0x72, // r
  SETITEM: 0x73, // s
  TUPLE: 0x74, // t
  SETITEMS: 0x75, // u
  EMPTY_DICT: 0x7d, // }
  PROTO: 0x80,
  NEWOBJ: 0x81,
  BINBYTES: 0x42, // B
  SHORT_BINBYTES: 0x43, // C
  TUPLE1: 0x85,
  TUPLE2: 0x86,
  TUPLE3: 0x87,
  NEWTRUE: 0x88,
  NEWFALSE: 0x89,
  LONG1: 0x8a,
  LONG4: 0x8b,
  SHORT_BINUNICODE: 0x8c,
  BINUNICODE8: 0x8d,
  BINBYTES8: 0x8e,
  EMPTY_SET: 0x8f,
  ADDITEMS: 0x90,
  FROZENSET: 0x91,
  NEWOBJ_EX: 0x92,
  STACK_GLOBAL: 0x93,
  MEMOIZE: 0x94,
  FRAME: 0x95,
  BYTEARRAY8: 0x96,
  NEXT_BUFFER: 0x97,
  READONLY_BUFFER: 0x98,
}

// Opcodes that would build arbitrary Python objects. A memory snapshot never
// contains them, and honouring them is exactly what makes pickle unsafe, so we
// name them in the error rather than silently returning something half-read.
const UNSAFE = new Set([
  OP.GLOBAL,
  OP.STACK_GLOBAL,
  OP.REDUCE,
  OP.BUILD,
  OP.OBJ,
  OP.NEWOBJ,
  OP.NEWOBJ_EX,
])

const utf8 = new TextDecoder('utf-8')

export class UnpickleError extends Error {}

/**
 * Decode a pickled value from bytes.
 *
 * Python tuples come back as arrays and dicts as plain objects, which is lossy
 * in general but exact for snapshots: every dict key in one is a string.
 *
 * @param {ArrayBuffer|Uint8Array} input
 * @returns {unknown}
 */
export function unpickle(input) {
  const buf = input instanceof Uint8Array ? input : new Uint8Array(input)
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const len = buf.length
  const stack = []
  const marks = []
  // The memo is keyed by small consecutive integers, so an array beats a Map
  // by a wide margin. `memoCount` is Python's len(memo), which MEMOIZE uses as
  // the next key; it differs from memo.length only if BINPUT left holes.
  const memo = []
  let memoCount = 0
  let i = 0

  const need = (n) => {
    if (i + n > len) {
      throw new UnpickleError(`truncated pickle: wanted ${n} bytes at ${i}, have ${len - i}`)
    }
  }
  const u8 = () => { need(1); return buf[i++] }
  const u16 = () => { need(2); const v = view.getUint16(i, true); i += 2; return v }
  const i32 = () => { need(4); const v = view.getInt32(i, true); i += 4; return v }
  const u32 = () => { need(4); const v = view.getUint32(i, true); i += 4; return v }
  const u64 = () => { need(8); const v = view.getBigUint64(i, true); i += 8; return Number(v) }
  const bytes = (n) => { need(n); const b = buf.slice(i, i + n); i += n; return b }

  // Short ASCII strings (dict keys, filenames, function names) are built
  // directly: going through TextDecoder costs a subarray and a call into the
  // runtime each time, which dominates for strings this small.
  const str = (n) => {
    need(n)
    if (n <= 64) {
      let s = ''
      let k = i
      const end = i + n
      for (; k < end; k++) {
        const c = buf[k]
        if (c > 0x7f) { break }
        s += String.fromCharCode(c)
      }
      if (k === end) { i = end; return s }
    }
    const s = utf8.decode(buf.subarray(i, i + n))
    i += n
    return s
  }

  // Little-endian two's-complement integer of arbitrary width (LONG1/LONG4).
  // Addresses and time_us in a snapshot are ~2^48-2^51: those are added up
  // in doubles, which is exact below 2^53. Anything wider (or a negative
  // value wider than 6 bytes) goes through BigInt so it rounds exactly once.
  const longN = (n) => {
    need(n)
    if (n === 0) { return 0 }
    const top = buf[i + n - 1]
    if (n <= 6 || (n === 7 && top < 0x20) || (n === 8 && top === 0 && buf[i + 6] < 0x20)) {
      let v = 0
      for (let k = n - 1; k >= 0; k--) { v = v * 256 + buf[i + k] }
      if (top & 0x80) { v -= 2 ** (8 * n) } // sign-extend; only reachable for n <= 6
      i += n
      return v
    }
    let v = 0n
    for (let k = n - 1; k >= 0; k--) { v = (v << 8n) | BigInt(buf[i + k]) }
    if (top & 0x80) { v -= 1n << BigInt(8 * n) }
    i += n
    return Number(v)
  }

  const markAt = () => {
    if (marks.length === 0) { throw new UnpickleError(`no MARK on the stack at byte ${i}`) }
    return marks.pop()
  }
  const popMark = () => stack.splice(markAt())
  const memoPut = (k) => {
    if (memo[k] === undefined) { memoCount++ }
    memo[k] = stack[stack.length - 1]
  }

  // The case labels are literal numbers, not OP.* lookups, on purpose: V8
  // turns a switch over constant integers into a jump table, but a switch over
  // property loads into a chain of comparisons run in order for every opcode.
  // A large snapshot is tens of millions of opcodes. The names are in OP above.
  while (i < len) {
    const op = buf[i++]
    switch (op) {
      case 0x68: { // BINGET
        need(1)
        const v = memo[buf[i++]]
        if (v === undefined) { throw new UnpickleError(`memo miss for key ${buf[i - 1]} at byte ${i}`) }
        stack.push(v)
        break
      }
      case 0x6a: { // LONG_BINGET
        const k = u32()
        const v = memo[k]
        if (v === undefined) { throw new UnpickleError(`memo miss for key ${k} at byte ${i}`) }
        stack.push(v)
        break
      }
      case 0x94: // MEMOIZE
        if (stack.length === 0) { throw new UnpickleError(`MEMOIZE on an empty stack at byte ${i - 1}`) }
        memoPut(memoCount)
        break
      case 0x71: memoPut(u8()); break // BINPUT
      case 0x72: memoPut(u32()); break // LONG_BINPUT

      case 0x28: marks.push(stack.length); break // MARK
      case 0x7d: stack.push({}); break // EMPTY_DICT
      case 0x5d: stack.push([]); break // EMPTY_LIST
      case 0x29: stack.push([]); break // EMPTY_TUPLE
      case 0x8f: stack.push(new Set()); break // EMPTY_SET

      // SETITEMS / APPENDS / DICT read their items straight off the stack and
      // then truncate it, rather than splicing them out into a new array.
      case 0x75: { // SETITEMS
        const m = markAt()
        const d = stack[m - 1]
        for (let k = m; k + 1 < stack.length; k += 2) { d[stack[k]] = stack[k + 1] }
        stack.length = m
        break
      }
      case 0x65: { // APPENDS
        const m = markAt()
        const list = stack[m - 1]
        for (let k = m; k < stack.length; k++) { list.push(stack[k]) }
        stack.length = m
        break
      }
      case 0x64: { // DICT
        const m = markAt()
        const d = {}
        for (let k = m; k + 1 < stack.length; k += 2) { d[stack[k]] = stack[k + 1] }
        stack.length = m
        stack.push(d)
        break
      }
      case 0x73: { // SETITEM
        const v = stack.pop(), k = stack.pop()
        stack[stack.length - 1][k] = v
        break
      }
      case 0x61: { const v = stack.pop(); stack[stack.length - 1].push(v); break } // APPEND
      case 0x90: { // ADDITEMS
        const m = markAt()
        const set = stack[m - 1]
        for (let k = m; k < stack.length; k++) { set.add(stack[k]) }
        stack.length = m
        break
      }
      case 0x6c: stack.push(popMark()); break // LIST
      case 0x74: stack.push(popMark()); break // TUPLE
      case 0x91: stack.push(new Set(popMark())); break // FROZENSET
      case 0x85: stack.push([stack.pop()]); break // TUPLE1
      case 0x86: { const b = stack.pop(), a = stack.pop(); stack.push([a, b]); break } // TUPLE2
      case 0x87: { const c = stack.pop(), b = stack.pop(), a = stack.pop(); stack.push([a, b, c]); break } // TUPLE3

      case 0x4b: stack.push(u8()); break // BININT1
      case 0x4d: stack.push(u16()); break // BININT2
      case 0x4a: stack.push(i32()); break // BININT
      case 0x8a: stack.push(longN(u8())); break // LONG1
      case 0x8b: stack.push(longN(u32())); break // LONG4
      case 0x47: { need(8); stack.push(view.getFloat64(i, false)); i += 8; break } // BINFLOAT, big-endian

      case 0x8c: stack.push(str(u8())); break // SHORT_BINUNICODE
      case 0x58: stack.push(str(u32())); break // BINUNICODE
      case 0x8d: stack.push(str(u64())); break // BINUNICODE8
      case 0x43: stack.push(bytes(u8())); break // SHORT_BINBYTES
      case 0x42: stack.push(bytes(u32())); break // BINBYTES
      case 0x8e: case 0x96: stack.push(bytes(u64())); break // BINBYTES8, BYTEARRAY8

      case 0x4e: stack.push(null); break // NONE
      case 0x88: stack.push(true); break // NEWTRUE
      case 0x89: stack.push(false); break // NEWFALSE

      case 0x95: u64(); break // FRAME: a size hint; we already hold the whole buffer
      case 0x80: { // PROTO
        const p = u8()
        if (p > 5) { throw new UnpickleError(`pickle protocol ${p} is newer than 5`) }
        break
      }
      case 0x2e: // STOP
        if (stack.length !== 1) {
          throw new UnpickleError(`STOP with ${stack.length} values on the stack, expected 1`)
        }
        return stack[0]

      default:
        if (UNSAFE.has(op)) {
          throw new UnpickleError(
            `pickle opcode 0x${op.toString(16)} at byte ${i - 1} builds a Python object. ` +
            `This file is not a plain memory snapshot, and memory viz will not execute it.`,
          )
        }
        throw new UnpickleError(`unsupported pickle opcode 0x${op.toString(16)} at byte ${i - 1}`)
    }
  }
  throw new UnpickleError(`truncated pickle: ended at byte ${len} without a STOP`)
}
