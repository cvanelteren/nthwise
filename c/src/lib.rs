//! C99 FFI bindings for `nthwise`.
//!
//! All exported symbols follow C99 ABI conventions:
//! - Every fallible entry point returns `nthwise_status_t` (`0` on success).
//! - Error messages are stored in thread-local storage and retrieved via
//!   `nthwise_last_error()`.
//! - All Rust panics are caught at the FFI boundary and converted into
//!   `NTHWISE_ERR_PANIC`.
//! - All 2D and 3D arrays passed across the FFI boundary are contiguous
//!   row-major (C-order) buffers.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]
#![allow(non_camel_case_types)]

pub mod discrete;
pub mod epid;
pub mod gaussian;
pub mod impact;
pub mod knn;
pub mod lattices;
pub mod mixed;
pub mod neural;
pub mod types;

use ndarray::{ArrayView2, ArrayView3};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

pub type nthwise_status_t = i32;

pub const NTHWISE_OK: nthwise_status_t = 0;
pub const NTHWISE_ERR_INVALID_ARG: nthwise_status_t = 1;
pub const NTHWISE_ERR_COMPUTATION: nthwise_status_t = 2;
pub const NTHWISE_ERR_NULL_PTR: nthwise_status_t = 3;
pub const NTHWISE_ERR_PANIC: nthwise_status_t = 4;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static EMPTY_CSTR: &[u8] = b"\0";

pub(crate) fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cs);
    });
}

pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub(crate) fn ffi_try<F>(f: F) -> nthwise_status_t
where
    F: FnOnce() -> Result<(), (nthwise_status_t, String)>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NTHWISE_OK,
        Ok(Err((code, msg))) => {
            set_last_error(msg);
            code
        }
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("Rust panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("Rust panic: {s}")
            } else {
                "Rust panic across FFI boundary".to_string()
            };
            set_last_error(msg);
            NTHWISE_ERR_PANIC
        }
    }
}

pub(crate) fn err_null(name: &str) -> (nthwise_status_t, String) {
    (
        NTHWISE_ERR_NULL_PTR,
        format!("Null pointer passed for '{name}'"),
    )
}

pub(crate) fn err_arg(msg: impl Into<String>) -> (nthwise_status_t, String) {
    (NTHWISE_ERR_INVALID_ARG, msg.into())
}

pub(crate) fn err_comp(msg: impl Into<String>) -> (nthwise_status_t, String) {
    (NTHWISE_ERR_COMPUTATION, msg.into())
}

pub(crate) fn check_indices(n: usize, groups: &[&[usize]]) -> Result<(), String> {
    if groups.iter().any(|g| g.iter().any(|&i| i >= n)) {
        return Err(format!("Variable indices must lie in 0..{n}"));
    }
    Ok(())
}

pub(crate) fn check_subset_size(n: usize) -> Result<(), String> {
    if n >= 30 {
        return Err("The requested set of subsets is too large to enumerate".into());
    }
    Ok(())
}

pub(crate) unsafe fn slice_from_ptr<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> Result<&'a [T], (nthwise_status_t, String)> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(err_null(name));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

pub(crate) unsafe fn opt_slice_from_ptr<'a, T>(
    ptr: *const T,
    len: usize,
) -> Option<&'a [T]> {
    if ptr.is_null() {
        None
    } else if len == 0 {
        Some(&[])
    } else {
        Some(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

pub(crate) unsafe fn array2_from_ptr<'a, T>(
    ptr: *const T,
    nrows: usize,
    ncols: usize,
    name: &str,
) -> Result<ArrayView2<'a, T>, (nthwise_status_t, String)> {
    let total = nrows
        .checked_mul(ncols)
        .ok_or_else(|| err_arg(format!("Shape overflow for '{name}'")))?;
    let s = unsafe { slice_from_ptr(ptr, total, name)? };
    ArrayView2::from_shape((nrows, ncols), s)
        .map_err(|e| err_arg(format!("Invalid 2D shape for '{name}': {e}")))
}

pub(crate) unsafe fn array3_from_ptr<'a, T>(
    ptr: *const T,
    d0: usize,
    d1: usize,
    d2: usize,
    name: &str,
) -> Result<ArrayView3<'a, T>, (nthwise_status_t, String)> {
    let total = d0
        .checked_mul(d1)
        .and_then(|v| v.checked_mul(d2))
        .ok_or_else(|| err_arg(format!("Shape overflow for '{name}'")))?;
    let s = unsafe { slice_from_ptr(ptr, total, name)? };
    ArrayView3::from_shape((d0, d1, d2), s)
        .map_err(|e| err_arg(format!("Invalid 3D shape for '{name}': {e}")))
}

pub(crate) unsafe fn cstr_to_str<'a>(
    ptr: *const c_char,
    name: &str,
) -> Result<&'a str, (nthwise_status_t, String)> {
    if ptr.is_null() {
        return Err(err_null(name));
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| err_arg(format!("Invalid UTF-8 string for '{name}'")))
}

pub(crate) unsafe fn copy_to_out<T: Copy>(
    out: *mut T,
    src: &[T],
    name: &str,
) -> Result<(), (nthwise_status_t, String)> {
    if src.is_empty() {
        return Ok(());
    }
    if out.is_null() {
        return Err(err_null(name));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), out, src.len());
    }
    Ok(())
}

pub(crate) unsafe fn copy_array2_rowmajor<T: Copy>(
    out: *mut T,
    arr: &ndarray::Array2<T>,
    name: &str,
) -> Result<(), (nthwise_status_t, String)> {
    if let Some(s) = arr.as_slice() {
        unsafe { copy_to_out(out, s, name) }
    } else {
        let flat: Vec<T> = arr.iter().copied().collect();
        unsafe { copy_to_out(out, &flat, name) }
    }
}

pub(crate) unsafe fn copy_array3_rowmajor<T: Copy>(
    out: *mut T,
    arr: &ndarray::Array3<T>,
    name: &str,
) -> Result<(), (nthwise_status_t, String)> {
    if let Some(s) = arr.as_slice() {
        unsafe { copy_to_out(out, s, name) }
    } else {
        let flat: Vec<T> = arr.iter().copied().collect();
        unsafe { copy_to_out(out, &flat, name) }
    }
}

/// Return the NUL-terminated library version string (static lifetime).
#[unsafe(no_mangle)]
pub extern "C" fn nthwise_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Return the thread-local last error message, or an empty string if no error is set.
/// The returned pointer remains valid until the next `nthwise_*` call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn nthwise_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
        Some(cs) => cs.as_ptr(),
        None => EMPTY_CSTR.as_ptr() as *const c_char,
    })
}

/// Clear the thread-local last error message.
#[unsafe(no_mangle)]
pub extern "C" fn nthwise_clear_error() {
    clear_last_error();
}
