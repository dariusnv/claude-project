//! A pipeline the host refuses with a replacement's code in it is made
//! again from the translations the replacements stand in for.
//!
//! A replacement (`crate::shader_replace`) is our own code for a program.
//! Where a driver refuses the pipeline made with it, its draws were
//! dropped: the pass it fixes was gone altogether. The translation it
//! replaces is kept beside it ([`Shader::keep_original`]), and a pipeline
//! refused with a replacement in it is tried once more with every stage's
//! original translation, which draws the pass as it was before the fix.

use std::sync::{Arc, OnceLock};

use larp_shader::emit::HostShader;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_INVALID_CALL, DXGI_ERROR_UNSUPPORTED};

use super::host::{GraphicsState, HostPipeline};
use super::{Shader, Translated};

impl Shader {
    /// Keeps `host`, the translation `source` was before its replacement's
    /// code took its place, as a shader of its own.
    pub(super) fn keep_original(&self, source: &Translated, host: HostShader) {
        let translated = Translated {
            host,
            used: source.used.clone(),
            stores: source.stores,
            stores_by_address: source.stores_by_address,
            stores_images: source.stores_images,
            threads: source.threads,
            replaced: false,
            plan: OnceLock::new(),
            dxil_digest: OnceLock::new(),
        };
        let _ = self.original.set(Arc::new(Shader {
            stage: self.stage,
            hash: self.hash.clone(),
            cull: self.cull,
            container: self.container.clone(),
            translated: OnceLock::from(Some(translated)),
            quad: OnceLock::new(),
            fp16: self.fp16,
            rules: OnceLock::new(),
            builder: OnceLock::new(),
            stores_any: OnceLock::new(),
            original: OnceLock::new(),
        }));
    }
}

/// Whether a creation the host refused with `code` is tried again: the
/// codes a driver gives for code or state it does not take, not a lost
/// device or memory that ran out.
fn tried_again(code: windows::core::HRESULT) -> bool {
    code == E_FAIL || code == E_INVALIDARG || code == DXGI_ERROR_INVALID_CALL || code == DXGI_ERROR_UNSUPPORTED
}

impl HostPipeline {
    /// [`HostPipeline::new`], made again from the stages' original
    /// translations where the host refused it with a replacement among them.
    pub(in crate::pipeline) fn with_replacements(
        shaders: &[Arc<Shader>],
        graphics: Option<&GraphicsState>,
        quad: bool,
    ) -> Option<HostPipeline> {
        super::host::take_refusal();
        let first = Self::new(shaders, graphics, quad);
        if first.is_some() {
            return first;
        }
        let code = super::host::take_refusal()?;
        if !tried_again(code) || !shaders.iter().any(|s| s.original.get().is_some()) {
            return None;
        }
        let originals: Vec<Arc<Shader>> = shaders.iter().map(|s| s.original.get().unwrap_or(s).clone()).collect();
        tracing::warn!(?shaders, "host pipeline: refused with a replacement's code, made again from the original translations");
        let mut pipeline = Self::new(&originals, graphics, quad)?;
        // The original translation picks no structures from the view heap.
        for stage in &mut pipeline.stages {
            if stage.heap_structures && !stage.translated().replaced {
                stage.heap_structures = false;
            }
        }
        Some(pipeline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_refusal_of_code_or_state_is_tried_again() {
        use windows::Win32::Foundation::E_OUTOFMEMORY;
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
        assert!(tried_again(E_INVALIDARG));
        assert!(tried_again(E_FAIL));
        assert!(!tried_again(E_OUTOFMEMORY));
        assert!(!tried_again(DXGI_ERROR_DEVICE_REMOVED));
    }
}
