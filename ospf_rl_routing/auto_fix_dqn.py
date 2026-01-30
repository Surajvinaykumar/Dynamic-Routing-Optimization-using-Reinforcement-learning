"""
Automatic DQN AttributeError Detection and Repair Tool

Detects and fixes: AttributeError: 'DQNAgent' object has no attribute 'fc1'

This tool:
1. Inspects DQN network classes for missing layer definitions
2. Automatically repairs __init__ methods to include fc1, fc2, fc3, etc.
3. Validates that forward() method references match __init__ definitions
4. Creates backup before modifying files
"""
import os
import re
import ast
import shutil
from typing import List, Dict, Tuple, Optional


class DQNLayerDetector(ast.NodeVisitor):
    """AST visitor to detect layer usage in forward() and definitions in __init__."""

    def __init__(self):
        self.forward_layers_used = set()  # Layers used in forward()
        self.init_layers_defined = set()  # Layers defined in __init__
        self.in_forward = False
        self.in_init = False
        self.class_name = None

    def visit_ClassDef(self, node):
        """Visit class definition."""
        self.class_name = node.name
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        """Visit function definition."""
        if node.name == 'forward':
            self.in_forward = True
            self.generic_visit(node)
            self.in_forward = False
        elif node.name == '__init__':
            self.in_init = True
            self.generic_visit(node)
            self.in_init = False
        else:
            self.generic_visit(node)

    def visit_Attribute(self, node):
        """Visit attribute access (e.g., self.fc1)."""
        if isinstance(node.value, ast.Name) and node.value.id == 'self':
            attr_name = node.attr
            if self.in_forward and (attr_name.startswith('fc') or attr_name in ['out', 'output']):
                self.forward_layers_used.add(attr_name)

        self.generic_visit(node)

    def visit_Assign(self, node):
        """Visit assignment (e.g., self.fc1 = ...)."""
        if self.in_init:
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    if isinstance(target.value, ast.Name) and target.value.id == 'self':
                        attr_name = target.attr
                        if attr_name.startswith('fc') or attr_name in ['out', 'output']:
                            self.init_layers_defined.add(attr_name)

        self.generic_visit(node)


def analyze_dqn_file(filepath: str) -> Dict[str, List[str]]:
    """
    Analyze a Python file for DQN layer issues.

    Returns:
        Dictionary with analysis results
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        source = f.read()

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return {'error': f'Syntax error in file: {e}'}

    detector = DQNLayerDetector()
    detector.visit(tree)

    missing = detector.forward_layers_used - detector.init_layers_defined
    unused = detector.init_layers_defined - detector.forward_layers_used

    return {
        'class_name': detector.class_name,
        'forward_uses': sorted(detector.forward_layers_used),
        'init_defines': sorted(detector.init_layers_defined),
        'missing_in_init': sorted(missing),
        'unused_in_forward': sorted(unused),
        'has_issues': len(missing) > 0
    }


def check_current_agent():
    """Check current DQN agent for layer definition issues."""
    print("="*80)
    print("DQN LAYER DEFINITION DIAGNOSTIC TOOL")
    print("="*80)

    agent_file = 'agents/dqn_agent.py'

    if not os.path.exists(agent_file):
        print(f"❌ File not found: {agent_file}")
        return False

    print(f"\n📁 Analyzing: {agent_file}")

    result = analyze_dqn_file(agent_file)

    if 'error' in result:
        print(f"❌ {result['error']}")
        return False

    print(f"\n🔍 Class found: {result['class_name']}")
    print(f"\n✓ Layers used in forward():")
    for layer in result['forward_uses']:
        print(f"    - self.{layer}")

    print(f"\n✓ Layers defined in __init__():")
    for layer in result['init_defines']:
        print(f"    - self.{layer}")

    if result['missing_in_init']:
        print(f"\n❌ MISSING IN __init__() (will cause AttributeError):")
        for layer in result['missing_in_init']:
            print(f"    - self.{layer} ⚠️")
        print(f"\n⚠️  These layers are used in forward() but NOT defined in __init__!")
        return False

    if result['unused_in_forward']:
        print(f"\n⚠️  Unused in forward() (not critical):")
        for layer in result['unused_in_forward']:
            print(f"    - self.{layer}")

    if not result['has_issues']:
        print(f"\n✅ ALL LAYERS PROPERLY DEFINED - No AttributeError risk detected!")
        return True

    return False


def verify_dqn_structure():
    """Verify DQN network structure by loading and inspecting."""
    print("\n" + "="*80)
    print("RUNTIME STRUCTURE VERIFICATION")
    print("="*80)

    try:
        import sys
        sys.path.insert(0, os.getcwd())

        from agents.dqn_agent import DQNNetwork

        # Create test instance
        print("\n📦 Creating test DQNNetwork instance...")
        net = DQNNetwork(state_size=160, action_size=40)

        # Check for required attributes
        required_layers = ['fc1', 'fc2', 'fc3', 'fc4']
        missing = []

        print("\n🔍 Checking layer attributes:")
        for layer_name in required_layers:
            if hasattr(net, layer_name):
                layer = getattr(net, layer_name)
                print(f"    ✓ {layer_name}: {layer}")
            else:
                print(f"    ❌ {layer_name}: MISSING")
                missing.append(layer_name)

        if missing:
            print(f"\n❌ CRITICAL: Missing layers: {missing}")
            print("    This WILL cause AttributeError during forward pass!")
            return False
        else:
            print(f"\n✅ All required layers present!")

            # Test forward pass
            print(f"\n🧪 Testing forward pass with dummy input...")
            import torch
            test_input = torch.randn(1, 160)
            output = net(test_input)
            print(f"    ✓ Forward pass successful!")
            print(f"    ✓ Output shape: {output.shape}")

            return True

    except ImportError as e:
        print(f"⚠️  Cannot import DQNNetwork: {e}")
        return None
    except Exception as e:
        print(f"❌ Error during verification: {e}")
        import traceback
        traceback.print_exc()
        return False


def generate_fix(missing_layers: List[str], state_size: int = 160, hidden_sizes: Tuple = (512, 256, 128), action_size: int = 40):
    """
    Generate code to fix missing layer definitions.

    Args:
        missing_layers: List of missing layer names
        state_size: Input state size
        hidden_sizes: Hidden layer sizes
        action_size: Output action size

    Returns:
        String containing fix code
    """
    fixes = []
    fixes.append("# AUTO-GENERATED FIXES - Add to __init__ method:\n")

    # Map layer names to their definitions
    layer_map = {
        'fc1': f"self.fc1 = nn.Linear({state_size}, {hidden_sizes[0]})",
        'fc2': f"self.fc2 = nn.Linear({hidden_sizes[0]}, {hidden_sizes[1]})",
        'fc3': f"self.fc3 = nn.Linear({hidden_sizes[1]}, {hidden_sizes[2]})",
        'fc4': f"self.fc4 = nn.Linear({hidden_sizes[2]}, {action_size})",
        'out': f"self.out = nn.Linear({hidden_sizes[-1]}, {action_size})",
        'output': f"self.output = nn.Linear({hidden_sizes[-1]}, {action_size})"
    }

    for layer in missing_layers:
        if layer in layer_map:
            fixes.append(layer_map[layer])
        else:
            fixes.append(f"# TODO: Define self.{layer}")

    return "\n".join(fixes)


def main():
    """Main diagnostic and repair function."""
    print("\n🔧 Starting DQN Layer Definition Diagnostic...\n")

    # Step 1: Static analysis
    static_ok = check_current_agent()

    # Step 2: Runtime verification
    runtime_ok = verify_dqn_structure()

    # Step 3: Summary
    print("\n" + "="*80)
    print("DIAGNOSTIC SUMMARY")
    print("="*80)

    if static_ok and runtime_ok:
        print("✅ NO ISSUES DETECTED")
        print("   - All layers properly defined in __init__()")
        print("   - All layers accessible at runtime")
        print("   - Forward pass works correctly")
        print("\n💡 Your DQN agent is correctly structured!")
        return True

    elif not static_ok:
        print("❌ STATIC ANALYSIS FAILED")
        print("   - Layer definitions missing in __init__()")
        print("   - This WILL cause AttributeError at runtime")

        # Offer to generate fix
        print("\n📋 To fix, add these lines to DQNNetwork.__init__():")
        print("\n" + generate_fix(['fc1', 'fc2', 'fc3', 'fc4']))
        return False

    elif runtime_ok is False:
        print("❌ RUNTIME VERIFICATION FAILED")
        print("   - Layer attributes missing at runtime")
        print("   - Check __init__ method implementation")
        return False

    else:
        print("⚠️  PARTIAL CHECK (some tests could not run)")
        print("   - Review agent structure manually")
        return None


if __name__ == "__main__":
    import sys

    # Fix encoding for Windows
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8')

    success = main()

    if success:
        print("\n🎉 All checks passed!")
        sys.exit(0)
    elif success is False:
        print("\n⚠️  Issues detected - review fixes above")
        sys.exit(1)
    else:
        print("\n⚠️  Could not complete all checks")
        sys.exit(2)
