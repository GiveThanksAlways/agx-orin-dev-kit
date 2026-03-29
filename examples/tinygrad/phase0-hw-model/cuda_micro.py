"""
cuda_micro.py — Minimal CUDA runtime via ctypes + NVRTC
========================================================
Provides compile_kernel() and launch helpers so all microbenchmarks
can write raw CUDA C without depending on PyCUDA or nvcc.
Uses the same NVRTC / cuModuleLoadData / cuLaunchKernel path that tinygrad NV
backend uses, but stripped to essentials for microbenchmarking.
"""
import ctypes, os, sys, struct, time
from ctypes import c_void_p, c_int, c_size_t, c_char_p, byref, POINTER, c_uint, c_float

# ── locate libraries ──────────────────────────────────────────────────────────
def _find_lib(name):
    """Find a shared library, checking NixOS-style env vars first."""
    # CUDA_PATH is a directory; check for libcuda.so inside it
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        candidate = os.path.join(cuda_path, name)
        if os.path.isfile(candidate):
            return ctypes.CDLL(candidate)
    # Standard FHS paths
    for p in [f"/usr/lib/aarch64-linux-gnu/{name}", f"/usr/local/cuda/lib64/{name}",
              f"/run/opengl-driver/lib/{name}"]:
        if os.path.isfile(p):
            return ctypes.CDLL(p)
    # Let the dynamic linker search LD_LIBRARY_PATH
    return ctypes.CDLL(name)

_cuda = _find_lib("libcuda.so")
_nvrtc = ctypes.CDLL(os.environ.get("NVRTC_PATH", "libnvrtc.so"))

# ── CUDA driver API wrappers ─────────────────────────────────────────────────
def _check_cu(err, msg=""):
    if err != 0:
        err_name = ctypes.c_char_p()
        _cuda.cuGetErrorName(err, byref(err_name))
        err_str = ctypes.c_char_p()
        _cuda.cuGetErrorString(err, byref(err_str))
        raise RuntimeError(f"CUDA error {err} ({err_name.value.decode()}): {err_str.value.decode()} [{msg}]")

def _check_nvrtc(err, msg=""):
    if err != 0:
        err_str_fn = _nvrtc.nvrtcGetErrorString
        err_str_fn.restype = c_char_p
        raise RuntimeError(f"NVRTC error {err}: {err_str_fn(err).decode()} [{msg}]")

class CudaDevice:
    def __init__(self, device_id=0):
        _check_cu(_cuda.cuInit(0), "cuInit")
        self.dev = c_int()
        _check_cu(_cuda.cuDeviceGet(byref(self.dev), device_id), "cuDeviceGet")
        self.ctx = c_void_p()
        _check_cu(_cuda.cuCtxCreate_v2(byref(self.ctx), 0, self.dev), "cuCtxCreate")
        self.stream = c_void_p()
        _check_cu(_cuda.cuStreamCreate(byref(self.stream), 0), "cuStreamCreate")

    def get_attribute(self, attr):
        val = c_int()
        _check_cu(_cuda.cuDeviceGetAttribute(byref(val), attr, self.dev), f"cuDeviceGetAttribute({attr})")
        return val.value

    def malloc(self, nbytes):
        ptr = c_void_p()
        _check_cu(_cuda.cuMemAlloc_v2(byref(ptr), c_size_t(nbytes)), "cuMemAlloc")
        return ptr

    def free(self, ptr):
        _check_cu(_cuda.cuMemFree_v2(ptr), "cuMemFree")

    def memset(self, ptr, value, nbytes):
        _check_cu(_cuda.cuMemsetD8_v2(ptr, c_int(value), c_size_t(nbytes)), "cuMemsetD8")

    def malloc_managed(self, nbytes, attach_global=True):
        """Allocate managed (unified) memory accessible from both CPU and GPU.
        CU_MEM_ATTACH_GLOBAL = 1, CU_MEM_ATTACH_HOST = 2."""
        ptr = c_void_p()
        flags = 1 if attach_global else 2  # CU_MEM_ATTACH_GLOBAL / HOST
        _check_cu(_cuda.cuMemAllocManaged(byref(ptr), c_size_t(nbytes), c_uint(flags)),
                  "cuMemAllocManaged")
        return ptr

    def malloc_host_mapped(self, nbytes):
        """Allocate pinned host memory mapped into GPU address space (zero-copy).
        Returns (host_ptr, dev_ptr). Safe for concurrent CPU+GPU access on Jetson.
        Use cuMemFreeHost(host_ptr) to free."""
        host_ptr = c_void_p()
        CU_MEMHOSTALLOC_DEVICEMAP = 0x02
        _check_cu(_cuda.cuMemHostAlloc(byref(host_ptr), c_size_t(nbytes),
                                        c_uint(CU_MEMHOSTALLOC_DEVICEMAP)),
                  "cuMemHostAlloc")
        dev_ptr = c_void_p()
        _check_cu(_cuda.cuMemHostGetDevicePointer_v2(byref(dev_ptr), host_ptr, c_uint(0)),
                  "cuMemHostGetDevicePointer")
        return host_ptr, dev_ptr

    def free_host(self, host_ptr):
        """Free pinned host memory allocated with malloc_host_mapped."""
        _check_cu(_cuda.cuMemFreeHost(host_ptr), "cuMemFreeHost")

    def managed_ptr_as_host(self, ptr, nbytes):
        """Return a ctypes array backed by the managed pointer for CPU access."""
        return (ctypes.c_char * nbytes).from_address(ptr.value)

    def htod(self, dst, src_bytes):
        """Copy bytes (a bytes object) to device pointer."""
        buf = (ctypes.c_char * len(src_bytes))(*src_bytes)
        _check_cu(_cuda.cuMemcpyHtoD_v2(dst, buf, c_size_t(len(src_bytes))), "cuMemcpyHtoD")

    def dtoh(self, src, nbytes):
        """Copy nbytes from device pointer to host, return bytes."""
        buf = (ctypes.c_char * nbytes)()
        _check_cu(_cuda.cuMemcpyDtoH_v2(buf, src, c_size_t(nbytes)), "cuMemcpyDtoH")
        return bytes(buf)

    def sync(self):
        _check_cu(_cuda.cuStreamSynchronize(self.stream), "cuStreamSync")

    def destroy(self):
        _cuda.cuStreamDestroy_v2(self.stream)
        _cuda.cuCtxDestroy_v2(self.ctx)


def compile_kernel(source: str, func_name: str, arch: str = "sm_87") -> bytes:
    """Compile CUDA source string via NVRTC, return PTX bytes."""
    prog = c_void_p()
    src = source.encode() + b'\0'
    _check_nvrtc(_nvrtc.nvrtcCreateProgram(byref(prog), src, b"kernel.cu\0", 0, None, None), "nvrtcCreateProgram")

    opts = [f"--gpu-architecture={arch}".encode()]
    # Add CUDA include path for headers like cuda_fp16.h
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        include_dir = os.path.join(cuda_path, "include")
        if os.path.isdir(include_dir):
            opts.append(f"-I{include_dir}".encode())
    opts_arr = (c_char_p * len(opts))(*opts)
    err = _nvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
    if err != 0:
        log_size = c_size_t()
        _nvrtc.nvrtcGetProgramLogSize(prog, byref(log_size))
        log_buf = (ctypes.c_char * log_size.value)()
        _nvrtc.nvrtcGetProgramLog(prog, log_buf)
        raise RuntimeError(f"NVRTC compile failed:\n{log_buf.value.decode()}")

    ptx_size = c_size_t()
    _check_nvrtc(_nvrtc.nvrtcGetPTXSize(prog, byref(ptx_size)), "getPTXSize")
    ptx_buf = (ctypes.c_char * ptx_size.value)()
    _check_nvrtc(_nvrtc.nvrtcGetPTX(prog, ptx_buf), "getPTX")
    _nvrtc.nvrtcDestroyProgram(byref(prog))
    return bytes(ptx_buf)


def load_module(dev: CudaDevice, ptx: bytes):
    """Load PTX into a CUmodule."""
    mod = c_void_p()
    _check_cu(_cuda.cuModuleLoadData(byref(mod), ptx), "cuModuleLoadData")
    return mod


def get_function(mod, name: str):
    """Get CUfunction from module."""
    func = c_void_p()
    _check_cu(_cuda.cuModuleGetFunction(byref(func), mod, name.encode()), "cuModuleGetFunction")
    return func


def launch_kernel(dev: CudaDevice, func, grid, block, args, shared_mem=0):
    """
    Launch a kernel.
    args: list of ctypes values (c_void_p for pointers, c_int for ints, etc.)
    grid: (gx, gy, gz)
    block: (bx, by, bz)
    """
    # build kernel params array: array of pointers to each arg
    params = (c_void_p * len(args))()
    arg_storage = []  # prevent GC
    for i, arg in enumerate(args):
        if not isinstance(arg, ctypes._SimpleCData):
            raise TypeError(f"arg {i} must be a ctypes type, got {type(arg)}")
        arg_storage.append(arg)
        params[i] = ctypes.cast(byref(arg), c_void_p)

    _check_cu(_cuda.cuLaunchKernel(
        func,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        shared_mem, dev.stream,
        params, None
    ), "cuLaunchKernel")


def time_kernel(dev: CudaDevice, func, grid, block, args, shared_mem=0,
                warmup=5, iters=20):
    """Time a kernel launch. Returns median time in seconds."""
    for _ in range(warmup):
        launch_kernel(dev, func, grid, block, args, shared_mem)
    dev.sync()

    times = []
    for _ in range(iters):
        # Use CUDA events for precise timing
        start_ev = c_void_p()
        end_ev = c_void_p()
        _check_cu(_cuda.cuEventCreate(byref(start_ev), 0), "cuEventCreate")
        _check_cu(_cuda.cuEventCreate(byref(end_ev), 0), "cuEventCreate")

        _check_cu(_cuda.cuEventRecord(start_ev, dev.stream), "cuEventRecord")
        launch_kernel(dev, func, grid, block, args, shared_mem)
        _check_cu(_cuda.cuEventRecord(end_ev, dev.stream), "cuEventRecord")
        _check_cu(_cuda.cuEventSynchronize(end_ev), "cuEventSync")

        elapsed = c_float()
        _check_cu(_cuda.cuEventElapsedTime(byref(elapsed), start_ev, end_ev), "cuEventElapsedTime")
        times.append(elapsed.value / 1000.0)  # ms -> seconds

        _cuda.cuEventDestroy_v2(start_ev)
        _cuda.cuEventDestroy_v2(end_ev)

    times.sort()
    return times[len(times) // 2]  # median


def create_event(dev: CudaDevice):
    ev = c_void_p()
    _check_cu(_cuda.cuEventCreate(byref(ev), 0), "cuEventCreate")
    return ev

def record_event(dev: CudaDevice, ev):
    _check_cu(_cuda.cuEventRecord(ev, dev.stream), "cuEventRecord")

def sync_event(ev):
    _check_cu(_cuda.cuEventSynchronize(ev), "cuEventSync")

def event_elapsed_ms(start, end):
    elapsed = c_float()
    _check_cu(_cuda.cuEventElapsedTime(byref(elapsed), start, end), "cuEventElapsedTime")
    return elapsed.value

def destroy_event(ev):
    _cuda.cuEventDestroy_v2(ev)
