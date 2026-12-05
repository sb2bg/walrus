//! Globals, module bindings and imports.

use super::*;
use crate::arenas::{DictKey, StringKey};
use crate::function::{VmModuleBinding, WalrusFunction};
use crate::structs::StructDefinition;

impl<'a> VM<'a> {
    /// Make this VM's top level read and write the globals of an existing
    /// module (used by the REPL to keep state between inputs).
    pub fn bind_main_to_module(&mut self, module_key: DictKey) -> WalrusResult<()> {
        let binding = self.build_module_binding(module_key)?;
        let main = &mut self
            .call_stack
            .first_mut()
            .expect("a VM has a main frame")
            .function;
        Rc::make_mut(main).module_binding = Some(binding);
        Ok(())
    }

    fn build_module_binding(&mut self, module_key: DictKey) -> WalrusResult<Rc<VmModuleBinding>> {
        let global_keys: Vec<StringKey> = self
            .global_names
            .iter()
            .map(|name| self.heap.intern(name))
            .collect();
        let module = self.heap.get_module(module_key)?;
        let global_values: Vec<Value> = global_keys
            .iter()
            .map(|&key| {
                module
                    .get(&Value::String(key))
                    .copied()
                    .unwrap_or(Value::Void)
            })
            .collect();
        Ok(self.new_binding(module_key, global_keys, global_values))
    }

    fn new_binding(
        &self,
        module_key: DictKey,
        global_keys: Vec<StringKey>,
        global_values: Vec<Value>,
    ) -> Rc<VmModuleBinding> {
        Rc::new(VmModuleBinding {
            module_key,
            global_keys: global_keys.into(),
            global_values: global_values.into(),
            source_map: self.source_ref.source_map(),
            file_id: self.source_ref.file_id(),
            source: self.source_ref.source_handle(),
            filename: self.source_ref.filename_handle(),
        })
    }

    // ------------------------------------------------------------------
    // Globals
    // ------------------------------------------------------------------

    #[inline]
    pub(super) fn load_global(&self, index: usize) -> WalrusResult<Value> {
        let Some(binding) = &self.frame().function.module_binding else {
            return match self.globals.get(index) {
                Some(&value) => Ok(value),
                None => Err(self.undefined_global(index)),
            };
        };

        let Some(&name) = binding.global_keys.get(index) else {
            return Err(self.undefined_global(index));
        };
        match self
            .heap
            .get_module(binding.module_key)?
            .get(&Value::String(name))
        {
            Some(&value) => Ok(value),
            // Not exported (for example the implicit `core` import): use the
            // value the module had when it finished loading.
            None => Ok(binding
                .global_values
                .get(index)
                .copied()
                .unwrap_or(Value::Void)),
        }
    }

    pub(super) fn store_global(&mut self, index: usize, value: Value) -> WalrusResult<()> {
        let Some(binding) = self.frame().function.module_binding.clone() else {
            if index >= self.globals.len() {
                self.globals.resize(index + 1, Value::Void);
            }
            self.globals[index] = value;
            return Ok(());
        };

        let Some(&name) = binding.global_keys.get(index) else {
            return Err(self.undefined_global(index));
        };
        let value = self.bind_exported_value_to_module(value, &binding)?;
        self.heap
            .get_mut_module(binding.module_key)?
            .insert(Value::String(name), value);
        Ok(())
    }

    #[cold]
    fn undefined_global(&self, index: usize) -> Box<WalrusError> {
        let binding = self.frame().function.module_binding.as_deref();
        let name = binding
            .and_then(|binding| binding.global_keys.get(index))
            .and_then(|&key| self.heap.get_string(key).ok())
            .or_else(|| self.global_names.get(index).map(String::as_str))
            .map_or_else(|| format!("<global[{index}]>"), str::to_string);

        let span = self.current_span();
        let context = match binding {
            Some(binding) => {
                let span = if span.file_id().is_unknown() {
                    span.with_file_id(binding.file_id)
                } else {
                    span
                };
                crate::error::ErrorContext::from_source_map(span, binding.source_map.clone())
            }
            None => self.source_ref.error_context(span),
        };
        Box::new(WalrusError::UndefinedVariable { name, context })
    }

    // ------------------------------------------------------------------
    // Modules
    // ------------------------------------------------------------------

    /// Make functions and struct methods defined by a module resolve their
    /// globals in that module after they are imported elsewhere.
    fn bind_exported_value_to_module(
        &mut self,
        value: Value,
        binding: &Rc<VmModuleBinding>,
    ) -> WalrusResult<Value> {
        let rebind = |function: &WalrusFunction| match function {
            WalrusFunction::Vm(function) => {
                WalrusFunction::Vm(Rc::new(crate::function::VmFunction {
                    module_binding: Some(Rc::clone(binding)),
                    ..(**function).clone()
                }))
            }
            native => native.clone(),
        };

        match value {
            Value::Function(key) => match self.heap.get_function(key)? {
                function @ WalrusFunction::Vm(_) => {
                    let bound = rebind(function);
                    Ok(Value::Function(self.heap.alloc_function(bound)))
                }
                WalrusFunction::Native(_) => Ok(value),
            },
            Value::StructDef(key) => {
                let original = self.heap.get_struct_def(key)?;
                let mut rebound = StructDefinition::new(original.shared_name());
                for (name, method) in original.methods().iter() {
                    rebound.add_method(name, rebind(method));
                }
                if let Some(init) = original.init_name() {
                    rebound.set_init(init);
                }
                Ok(self.heap.push(HeapValue::StructDef(rebound)))
            }
            _ => Ok(value),
        }
    }

    /// Package this VM's globals as a module value after its code has run.
    pub fn export_globals_as_module(&mut self) -> WalrusResult<Value> {
        let global_keys: Vec<StringKey> = self
            .global_names
            .iter()
            .map(|name| self.heap.intern(name))
            .collect();

        let module = self.heap.push(HeapValue::Module(FxHashMap::default()));
        let Value::Module(module_key) = module else {
            unreachable!("module allocation returns a module");
        };
        let binding = self.new_binding(module_key, global_keys.clone(), self.globals.clone());

        for (index, &key) in global_keys.iter().enumerate() {
            if self.global_names[index] == "_" {
                continue;
            }
            let value = self.globals.get(index).copied().unwrap_or(Value::Void);
            let exported = self.bind_exported_value_to_module(value, &binding)?;
            self.heap
                .get_mut_module(module_key)?
                .insert(Value::String(key), exported);
        }

        Ok(module)
    }

    /// Evaluate `import name`. Standard library modules are built from the
    /// native registry; file modules run in a nested VM on this VM's heap.
    /// Either way the result is cached, so a module runs once per program.
    pub(super) fn import(&mut self, name: Value) -> WalrusResult<Value> {
        let Value::String(name_key) = name else {
            return Err(Box::new(WalrusError::TypeMismatch {
                expected: "string".to_string(),
                found: name.get_type().to_string(),
                context: self.error_context(),
            }));
        };
        let module_name = self.heap.get_string(name_key)?.to_string();

        if let Some(functions) = crate::native_registry::module_functions(&module_name) {
            return Ok(self.std_module(&module_name, &functions));
        }
        if let Some(source) = crate::stdlib::walrus_module(&module_name) {
            return self.embedded_module(&module_name, source);
        }

        if module_name.starts_with("std/") {
            return Err(Box::new(WalrusError::ModuleNotFound {
                module: module_name,
                context: self.error_context(),
            }));
        }

        let path = crate::program::resolve_module_path(&module_name, self.source_ref.filename())?;
        let cache_key = path.to_string_lossy().into_owned();
        if let Some(module) = self.heap.cached_module(&cache_key) {
            return Ok(module);
        }
        if !self.heap.begin_module_load(&cache_key) {
            return Err(Box::new(WalrusError::CircularImport {
                module: module_name,
            }));
        }

        // The module runs on this heap while this VM is paused, so everything
        // this VM keeps alive must stay alive through the module's collections.
        let roots = self.collect_roots();
        let heap = std::mem::take(&mut self.heap);
        let (result, heap) =
            crate::program::run_module(path, self.source_ref.source_map(), heap, roots);
        self.heap = heap;
        self.heap.end_module_load(&cache_key);

        let module = result?;
        self.heap.cache_module(cache_key, module);
        Ok(module)
    }

    /// A standard library module written in Walrus (see
    /// `stdlib::walrus_module`), run on this heap the first time it is
    /// imported. The methods module (`methods::WALRUS_METHODS`) runs the
    /// same way.
    pub(super) fn embedded_module(&mut self, name: &str, source: &str) -> WalrusResult<Value> {
        let cache_key = format!("std:{name}");
        if let Some(module) = self.heap.cached_module(&cache_key) {
            return Ok(module);
        }
        if !self.heap.begin_module_load(&cache_key) {
            return Err(Box::new(WalrusError::CircularImport {
                module: name.to_string(),
            }));
        }
        let roots = self.collect_roots();
        let heap = std::mem::take(&mut self.heap);
        let (result, heap) = crate::program::run_embedded_module(
            &format!("<{name}>"),
            source,
            self.source_ref.source_map(),
            heap,
            roots,
        );
        self.heap = heap;
        self.heap.end_module_load(&cache_key);
        let module = result?;
        self.heap.cache_module(cache_key, module);
        Ok(module)
    }

    fn std_module(&mut self, name: &str, functions: &[crate::function::NativeFunction]) -> Value {
        let cache_key = format!("std:{name}");
        if let Some(module) = self.heap.cached_module(&cache_key) {
            return module;
        }

        let mut members = FxHashMap::default();
        for &function in functions {
            let key = self.heap.push(HeapValue::String(function.name()));
            let value = self
                .heap
                .push(HeapValue::Function(WalrusFunction::Native(function)));
            members.insert(key, value);
        }
        let module = self.heap.push(HeapValue::Module(members));
        self.heap.cache_module(cache_key, module);
        module
    }
}
