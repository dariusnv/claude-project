//! Command signatures: the record layout of indirect execution. Kept for
//! translating it later.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const SIGNATURE_IIDS: [Iid; 4] = [
    guid(
        0xc36a797c,
        0xec80,
        0x4f0a,
        [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Desc {
    stride: u32,
    count: u32,
    /// Each a type and up to three 32-bit fields.
    arguments: *const [u32; 4],
    nodes: u32,
}

#[repr(C)]
pub(crate) struct Signature {
    object: Object,
    pub(crate) stride: u32,
    pub(crate) arguments: Vec<[u32; 4]>,
    /// The host command signature that executes it, made with it: for one
    /// argument of a draw, indexed draw, dispatch, mesh dispatch or the
    /// console's single-pass dispatch (105, run as a dispatch); none for
    /// anything else.
    pub(crate) host: Option<&'static windows::Win32::Graphics::Direct3D12::ID3D12CommandSignature>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    _root: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.arguments.is_null() && desc.count > 0 {
        return E_INVALIDARG;
    }
    let arguments = if desc.count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` argument descriptions.
        unsafe { std::slice::from_raw_parts(desc.arguments, desc.count as usize) }.to_vec()
    };
    const DISPATCH: u32 = 2;
    const DISPATCH_SINGLE: u32 = 105;
    let host = match arguments.as_slice() {
        [[kind @ (0 | 1 | DISPATCH | 10 | DISPATCH_SINGLE), ..]] => {
            let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
            crate::draw::host_signature_made(kind, desc.stride)
        }
        _ => None,
    };
    let signature = Box::new(Signature {
        object: Object::new(&FUNCTIONS),
        stride: desc.stride,
        arguments,
        host,
    });
    object::hand_out(signature, iid, &SIGNATURE_IIDS, out)
}

/// A signature: its record stride, its arguments (type, then up to three
/// fields each) and its host command signature.
pub(crate) fn layout<'a>(this: This) -> Option<&'a Signature> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our signatures.
    Some(unsafe { &*this.cast::<Signature>() })
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &SIGNATURE_IIDS).then_some(this);
    object::answer(found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Signature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
