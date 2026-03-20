import torch
import triton
import triton.language as tl
DEVICE = torch.device(f'cuda:{torch.cuda.current_device()}')

def add(x, y):
    output = torch.empty_like(x)

    assert x.device == DEVICE and y.device == DEVICE

    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']))


def test_add_kernel(size, atol=le-3, rtol=le-3, device=DEVICE):
    torch.manual_seed(0)
    x = torch.randn(size, device=DEVICE)
    y = torch.randn(size, device=DEVICE)
    z_tri = add(x, y)
    z_ref = x + y

    torch.testing.asset_close(z_tri, z_ref,atol=atol, rtol=rtol)
    print("passed")