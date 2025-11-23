"""
Method registry for automatic pruning method discovery.
No need to edit multiple files when adding new methods!
"""
from typing import Dict, Callable
import importlib
import inspect
import os
import glob
import sys


class PruningMethodRegistry:
    """Centralized registry for all pruning methods."""
    
    def __init__(self):
        self._methods: Dict[str, Callable] = {}
        self._descriptions: Dict[str, str] = {}
    
    def register(self, name: str, description: str = ""):
        """Decorator to register a pruning method."""
        def decorator(func):
            self._methods[name] = func
            self._descriptions[name] = description
            return func
        return decorator
    
    def get_method(self, name: str) -> Callable:
        """Get a registered pruning method."""
        if name not in self._methods:
            raise ValueError(f"Unknown method: {name}. Available: {list(self._methods.keys())}")
        return self._methods[name]
    
    def list_methods(self):
        """List all registered methods."""
        return sorted(list(self._methods.keys()))
    
    def get_description(self, name: str) -> str:
        """Get description for a method."""
        return self._descriptions.get(name, "No description")


# Global registry instance
registry = PruningMethodRegistry()


def auto_discover_methods():
    """
    Automatically discover and register all pruning methods.
    Looks for ts_sequential (or similar) functions in prune/*.py files.
    """
    prune_dir = os.path.dirname(__file__)
    method_files = glob.glob(os.path.join(prune_dir, "*.py"))
    
    discovered = 0
    failed = []
    
    # Add parent directory to path if needed (for standalone testing)
    parent_dir = os.path.dirname(prune_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    for filepath in method_files:
        filename = os.path.basename(filepath)
        
        # Skip special files
        if filename in ["__init__.py", "registry.py"]:
            continue
        
        module_name = filename[:-3]  # Remove .py
        
        try:
            # Import the module
            module = importlib.import_module(f"prune.{module_name}")
            
            # Look for any function that looks like a pruning method
            # Priority order: ts_sequential > specific variants
            function_candidates = [
                'ts_sequential',
                'ts_sequential_sum',
                'ts_sequential_first_t', 
                'ts_sequential_first_stable',
                'mag_sequential',
                'ffn_sequential'
            ]
            
            for func_name in function_candidates:
                if hasattr(module, func_name):
                    func = getattr(module, func_name)
                    
                    # Get description from docstring
                    doc = inspect.getdoc(func) or f"Pruning method from {module_name}"
                    first_line = doc.split('\n')[0]
                    
                    # Register it using the module name as the method name
                    registry._methods[module_name] = func
                    registry._descriptions[module_name] = first_line
                    discovered += 1
                    break  # Found one, move to next module
                
        except Exception as e:
            failed.append((module_name, str(e)))
    
    print(f"Auto-discovered {discovered} pruning methods")
    
    if failed:
        print(f"Warning: Failed to load {len(failed)} modules:")
        for name, error in failed:
            print(f"  - {name}: {error}")


if __name__ == "__main__":
    auto_discover_methods()
    print(f"\n{'='*60}")
    print("DISCOVERED METHODS:")
    print(f"{'='*60}")
    if not registry.list_methods():
        print("  ❌ NO METHODS FOUND!")
    else:
        for name in registry.list_methods():
            desc = registry.get_description(name)
            print(f"  ✓ {name}")
            print(f"    → {desc}")
    print(f"{'='*60}")
    print(f"Total: {len(registry.list_methods())} methods")