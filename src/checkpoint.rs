//! Reads a PyTorch `checkpoint.pt` (zip with a pickled dict and raw float32 storages) without PyTorch.
//!
//! Only the pickle opcodes and the three globals that `torch.save` writes for these models are accepted. Nothing in
//! the file is ever executed: an unknown opcode or global is an error.

use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::io::{Cursor, Read};

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum Value {
    None,
    /// Present in the file, not used by the service.
    Bool,
    Int(i64),
    Float,
    Str(String),
    Seq(Vec<Value>),
    Dict(Vec<(String, Value)>),
    Tensor(Tensor),
    Global(String),
    /// Index of a list or dict that is still being filled (only while unpickling).
    Ref(usize),
    Mark,
}

impl Value {
    pub fn get(&self, key: &str) -> Result<&Value> {
        self.find(key).ok_or_else(|| anyhow!("checkpoint: missing key '{key}'"))
    }
    pub fn find(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Dict(d) => d.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn tensor(&self) -> Result<&Tensor> {
        match self {
            Value::Tensor(t) => Ok(t),
            _ => bail!("checkpoint: expected a tensor"),
        }
    }
    pub fn seq(&self) -> Result<&[Value]> {
        match self {
            Value::Seq(s) => Ok(s),
            _ => bail!("checkpoint: expected a list"),
        }
    }
    pub fn str(&self) -> Result<&str> {
        match self {
            Value::Str(s) => Ok(s),
            _ => bail!("checkpoint: expected a string"),
        }
    }
    pub fn strings(&self) -> Result<Vec<String>> {
        self.seq()?.iter().map(|v| v.str().map(str::to_owned)).collect()
    }
    fn int(&self) -> Result<i64> {
        match self {
            Value::Int(i) => Ok(*i),
            _ => bail!("checkpoint: expected an integer"),
        }
    }
}

pub fn read(raw: &[u8]) -> Result<Value> {
    let mut zip = zip::ZipArchive::new(Cursor::new(raw)).context("checkpoint is not a zip archive")?;
    let mut files = HashMap::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i)?;
        let name = f.name().split_once('/').map(|(_, n)| n.to_owned()).unwrap_or_default();
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        files.insert(name, bytes);
    }
    if files.get("byteorder").is_some_and(|b| b != b"little") {
        bail!("checkpoint: big-endian storages are not supported");
    }
    let pickle = files.get("data.pkl").ok_or_else(|| anyhow!("checkpoint: data.pkl is missing"))?;
    unpickle(pickle, &files)
}

struct Bytes<'a>(&'a [u8], usize);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.1.checked_add(n).filter(|e| *e <= self.0.len()).ok_or_else(|| anyhow!("pickle ends early"))?;
        let s = &self.0[self.1..end];
        self.1 = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn line(&mut self) -> Result<String> {
        let mut s = Vec::new();
        loop {
            match self.u8()? {
                b'\n' => return Ok(String::from_utf8(s)?),
                c => s.push(c),
            }
        }
    }
}

fn unpickle(p: &[u8], files: &HashMap<String, Vec<u8>>) -> Result<Value> {
    let mut b = Bytes(p, 0);
    let mut stack: Vec<Value> = Vec::new();
    let mut memo: HashMap<u32, Value> = HashMap::new();
    // Lists and dicts live here while they are filled, because the memo can point at them before they are complete.
    let mut heap: Vec<Value> = Vec::new();
    let pop = |s: &mut Vec<Value>| s.pop().ok_or_else(|| anyhow!("pickle stack is empty"));
    let to_mark = |s: &mut Vec<Value>| -> Result<Vec<Value>> {
        let i = s.iter().rposition(|v| matches!(v, Value::Mark)).ok_or_else(|| anyhow!("pickle mark is missing"))?;
        let items = s.split_off(i + 1);
        s.pop();
        Ok(items)
    };
    loop {
        match b.u8()? {
            0x80 => {
                b.u8()?;
            }
            b'(' => stack.push(Value::Mark),
            b'}' => stack.push(alloc(&mut heap, Value::Dict(vec![]))),
            b']' => stack.push(alloc(&mut heap, Value::Seq(vec![]))),
            b')' => stack.push(Value::Seq(vec![])),
            b'N' => stack.push(Value::None),
            0x88 | 0x89 => stack.push(Value::Bool),
            b'K' => stack.push(Value::Int(b.u8()? as i64)),
            b'M' => stack.push(Value::Int(u16::from_le_bytes(b.take(2)?.try_into()?) as i64)),
            b'J' => stack.push(Value::Int(i32::from_le_bytes(b.take(4)?.try_into()?) as i64)),
            b'G' => {
                b.take(8)?;
                stack.push(Value::Float);
            }
            b'X' => {
                let n = b.u32()? as usize;
                stack.push(Value::Str(String::from_utf8(b.take(n)?.to_vec())?));
            }
            b'c' => {
                let name = format!("{} {}", b.line()?, b.line()?);
                if !["torch._utils _rebuild_tensor_v2", "torch FloatStorage", "collections OrderedDict"].contains(&name.as_str()) {
                    bail!("checkpoint: global '{name}' is not allowed");
                }
                stack.push(Value::Global(name));
            }
            b'q' => {
                let k = b.u8()? as u32;
                memo.insert(k, stack.last().ok_or_else(|| anyhow!("pickle stack is empty"))?.clone());
            }
            b'r' => {
                let k = b.u32()?;
                memo.insert(k, stack.last().ok_or_else(|| anyhow!("pickle stack is empty"))?.clone());
            }
            op @ (b'h' | b'j') => {
                let k = if op == b'h' { b.u8()? as u32 } else { b.u32()? };
                let v = memo.get(&k).cloned().ok_or_else(|| anyhow!("pickle memo {k} is missing"))?;
                stack.push(v);
            }
            b't' => {
                let v = to_mark(&mut stack)?;
                stack.push(Value::Seq(v));
            }
            op @ (0x85..=0x87) => {
                let n = (op - 0x84) as usize;
                let at = stack.len().checked_sub(n).ok_or_else(|| anyhow!("pickle stack is too short"))?;
                let v = stack.split_off(at);
                stack.push(Value::Seq(v));
            }
            b'a' => {
                let v = pop(&mut stack)?;
                match top(&stack, &mut heap) {
                    Some(Value::Seq(s)) => s.push(v),
                    _ => bail!("pickle append without a list"),
                }
            }
            b'e' => {
                let v = to_mark(&mut stack)?;
                match top(&stack, &mut heap) {
                    Some(Value::Seq(s)) => s.extend(v),
                    _ => bail!("pickle append without a list"),
                }
            }
            op @ (b's' | b'u') => {
                let v = if op == b'u' {
                    to_mark(&mut stack)?
                } else {
                    let value = pop(&mut stack)?;
                    vec![pop(&mut stack)?, value]
                };
                let Some(Value::Dict(d)) = top(&stack, &mut heap) else { bail!("pickle item without a dict") };
                let mut it = v.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    d.push((k.str()?.to_owned(), v));
                }
            }
            b'Q' => {
                // ('storage', FloatStorage, '<key>', 'cpu', numel)
                let id = pop(&mut stack)?;
                let key = id.seq()?.get(2).ok_or_else(|| anyhow!("bad storage id"))?.str()?.to_owned();
                let raw = files.get(&format!("data/{key}")).ok_or_else(|| anyhow!("storage {key} is missing"))?;
                let data: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                stack.push(Value::Tensor(Tensor { shape: vec![data.len()], data }));
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let Value::Global(name) = pop(&mut stack)? else { bail!("pickle reduce without a global") };
                stack.push(match name.as_str() {
                    "collections OrderedDict" => alloc(&mut heap, Value::Dict(vec![])),
                    "torch._utils _rebuild_tensor_v2" => Value::Tensor(rebuild(args.seq()?)?),
                    _ => bail!("checkpoint: '{name}' cannot be called"),
                });
            }
            b'.' => return resolve(&pop(&mut stack)?, &heap, 0),
            op => bail!("checkpoint: pickle opcode 0x{op:02x} is not supported"),
        }
    }
}

fn alloc(heap: &mut Vec<Value>, v: Value) -> Value {
    heap.push(v);
    Value::Ref(heap.len() - 1)
}

fn top<'a>(stack: &[Value], heap: &'a mut [Value]) -> Option<&'a mut Value> {
    match stack.last() {
        Some(Value::Ref(i)) => heap.get_mut(*i),
        _ => None,
    }
}

fn resolve(v: &Value, heap: &[Value], depth: usize) -> Result<Value> {
    if depth > 16 {
        bail!("checkpoint: nested too deeply");
    }
    Ok(match v {
        Value::Ref(i) => resolve(&heap[*i], heap, depth + 1)?,
        Value::Seq(s) => Value::Seq(s.iter().map(|x| resolve(x, heap, depth + 1)).collect::<Result<_>>()?),
        Value::Dict(d) => Value::Dict(d.iter().map(|(k, x)| Ok((k.clone(), resolve(x, heap, depth + 1)?))).collect::<Result<_>>()?),
        other => other.clone(),
    })
}

/// `_rebuild_tensor_v2(storage, offset, size, stride, ...)`, copied into row-major order.
fn rebuild(a: &[Value]) -> Result<Tensor> {
    if a.len() < 4 {
        bail!("tensor arguments are missing");
    }
    let ints = |v: &Value| -> Result<Vec<usize>> { v.seq()?.iter().map(|x| Ok(usize::try_from(x.int()?)?)).collect() };
    let (storage, offset) = (a[0].tensor()?, usize::try_from(a[1].int()?)?);
    let (shape, stride) = (ints(&a[2])?, ints(&a[3])?);
    if shape.len() != stride.len() || shape.len() > 2 {
        bail!("tensor with {} dimensions is not supported", shape.len());
    }
    let (rows, cols) = (if shape.len() == 2 { shape[0] } else { 1 }, shape.last().copied().unwrap_or(1));
    let (rs, cs) = (if shape.len() == 2 { stride[0] } else { 0 }, stride.last().copied().unwrap_or(0));
    let mut data = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            data.push(*storage.data.get(offset + r * rs + c * cs).ok_or_else(|| anyhow!("tensor exceeds its storage"))?);
        }
    }
    Ok(Tensor { shape, data })
}
