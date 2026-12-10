// Optional stateless pinhole projection leaf. No decisions, I/O or runtime policy.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>

static PyObject* carve(PyObject*, PyObject* args) {
    PyObject *po, *mo, *so;
    if (!PyArg_ParseTuple(args, "OOO", &po, &mo, &so)) return nullptr;
    PyObject* objects[] = {po, mo, so};
    int types[] = {NPY_DOUBLE, NPY_DOUBLE, NPY_BOOL};
    int ranks[] = {2, 3, 3};
    for (int i=0; i<3; ++i) {
        if (!PyArray_Check(objects[i])) {
            PyErr_SetString(PyExc_ValueError, "expected NumPy arrays"); return nullptr;
        }
        auto* a = reinterpret_cast<PyArrayObject*>(objects[i]);
        if (PyArray_TYPE(a)!=types[i] || PyArray_NDIM(a)!=ranks[i] ||
            !PyArray_ISCARRAY_RO(a) || !PyArray_ISNOTSWAPPED(a)) {
            PyErr_SetString(PyExc_ValueError, "invalid dtype, rank or layout"); return nullptr;
        }
    }
    auto* points = reinterpret_cast<PyArrayObject*>(po);
    auto* matrices = reinterpret_cast<PyArrayObject*>(mo);
    auto* masks = reinterpret_cast<PyArrayObject*>(so);
    npy_intp n=PyArray_DIM(points,0), m=PyArray_DIM(masks,0);
    npy_intp h=PyArray_DIM(masks,1), w=PyArray_DIM(masks,2);
    if (PyArray_DIM(points,1)!=3 || PyArray_DIM(matrices,0)!=m ||
        PyArray_DIM(matrices,1)!=3 || PyArray_DIM(matrices,2)!=4 || m<=0 || h<=0 || w<=0) {
        PyErr_SetString(PyExc_ValueError, "invalid shapes"); return nullptr;
    }
    auto* result = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(1, &n, NPY_BOOL));
    if (!result) return nullptr;
    const auto* p = static_cast<const double*>(PyArray_DATA(points));
    const auto* matrix = static_cast<const double*>(PyArray_DATA(matrices));
    const auto* mask = static_cast<const npy_bool*>(PyArray_DATA(masks));
    auto* out = static_cast<npy_bool*>(PyArray_DATA(result));
    // Keep the GIL: inputs cannot be resized by another Python thread during access.
    for (npy_intp i=0; i<n; ++i) {
        bool inside=true;
        for (npy_intp camera=0; camera<m && inside; ++camera) {
            const double* a=matrix+camera*12;
            double q[3];
            for (int row=0; row<3; ++row)
                q[row]=((p[3*i]*a[4*row]+p[3*i+1]*a[4*row+1])+
                         p[3*i+2]*a[4*row+2])+a[4*row+3];
            if (!(q[2]>0) || !std::isfinite(q[0]) || !std::isfinite(q[1]) || !std::isfinite(q[2])) {
                inside=false; break;
            }
            double x=std::floor(q[0]/q[2]+.5), y=std::floor(q[1]/q[2]+.5);
            if (!std::isfinite(x) || !std::isfinite(y) || x<0 || x>=w || y<0 || y>=h) {
                inside=false; break;
            }
            inside=mask[(camera*h+static_cast<npy_intp>(y))*w+static_cast<npy_intp>(x)];
        }
        out[i]=inside;
    }
    return reinterpret_cast<PyObject*>(result);
}
static PyMethodDef methods[] = {{"carve", carve, METH_VARARGS, "Pinhole all-view occupancy."},
                                {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "celltwin_native", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_celltwin_native() { import_array(); return PyModule_Create(&module); }
