#include "ggml-openmp.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

//
// buffer interface
//

static void * ggml_backend_openmp_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_LOG_WARN("%s: to be implemented\n", __func__);
    GGML_UNUSED(buffer);
    return NULL;
}

static void ggml_backend_openmp_buffer_set_tensor(
        ggml_backend_buffer_t buffer,
        struct ggml_tensor *  tensor,
        const void *          data,
        size_t                offset,
        size_t                size) {
    GGML_LOG_WARN("%s: to be implemented\n", __func__);
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static void ggml_backend_openmp_buffer_get_tensor(
        ggml_backend_buffer_t      buffer,
        const struct ggml_tensor * tensor,
        void *                     data,
        size_t                     offset,
        size_t                     size) {
    GGML_LOG_WARN("%s: to be implemented\n", __func__);
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static void ggml_backend_openmp_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_LOG_WARN("%s: to be implemented\n", __func__);
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static const struct ggml_backend_buffer_i ggml_backend_openmp_buffer_i = {
    /* .free_buffer     = */ NULL, // optional; to be implemented once alloc_buffer allocates
    /* .get_base        = */ ggml_backend_openmp_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_openmp_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_openmp_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_openmp_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

//
// buffer type interface
//

static const char * ggml_backend_openmp_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "OpenMP";
}

static ggml_backend_buffer_t ggml_backend_openmp_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_LOG_WARN("%s: to be implemented\n", __func__);
    GGML_UNUSED(buft);
    GGML_UNUSED(size);
    GGML_UNUSED(ggml_backend_openmp_buffer_i);
    return NULL;
}

static size_t ggml_backend_openmp_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    // to be implemented
    GGML_UNUSED(buft);
    return TENSOR_ALIGNMENT;
}

static const struct ggml_backend_buffer_type_i ggml_backend_openmp_buffer_type_i = {
    /* .get_name         = */ ggml_backend_openmp_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_openmp_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_openmp_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ NULL,
};

//
// backend interface
//

static ggml_guid_t ggml_backend_openmp_guid(void) {
    static ggml_guid guid = { 0x6f, 0x6d, 0x70, 0x74, 0x61, 0x72, 0x67, 0x65, 0x74, 0x2d, 0x67, 0x67, 0x6d, 0x6c, 0x00, 0x01 };
    return &guid;
}

static const char * ggml_backend_openmp_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "OpenMP";
}

static void ggml_backend_openmp_free(ggml_backend_t backend) {
    // to be implemented
    delete backend;
}

static enum ggml_status ggml_backend_openmp_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (ggml_op_is_empty(node->op)) {
            continue;
        }

        // to be implemented: dispatch OpenMP target ops
        GGML_LOG_WARN("%s: op %s to be implemented\n", __func__, ggml_op_name(node->op));
        return GGML_STATUS_FAILED;
    }

    return GGML_STATUS_SUCCESS;
}

static const struct ggml_backend_i ggml_backend_openmp_i = {
    /* .get_name                = */ ggml_backend_openmp_get_name,
    /* .free                    = */ ggml_backend_openmp_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_openmp_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

//
// device interface
//

static const char * ggml_backend_openmp_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "OpenMP";
}

static const char * ggml_backend_openmp_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "OpenMP target device (to be implemented)";
}

static void ggml_backend_openmp_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // to be implemented
    GGML_UNUSED(dev);
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_openmp_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_openmp_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_openmp_device_get_name(dev);
    props->description = ggml_backend_openmp_device_get_description(dev);
    props->type        = ggml_backend_openmp_device_get_type(dev);
    ggml_backend_openmp_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps        = {};
}

static ggml_backend_t ggml_backend_openmp_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    // to be implemented
    GGML_UNUSED(params);

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_openmp_guid(),
        /* .iface   = */ ggml_backend_openmp_i,
        /* .device  = */ dev,
        /* .context = */ NULL,
    };

    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_openmp_device_get_buffer_type(ggml_backend_dev_t dev) {
    static struct ggml_backend_buffer_type ggml_backend_openmp_buffer_type = {
        /* .iface   = */ ggml_backend_openmp_buffer_type_i,
        /* .device  = */ dev,
        /* .context = */ NULL,
    };

    return &ggml_backend_openmp_buffer_type;
}

static bool ggml_backend_openmp_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);

    if (ggml_op_is_empty(op->op)) {
        return true;
    }

    // to be implemented
    return false;
}

static bool ggml_backend_openmp_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft->device == dev;
}

static const struct ggml_backend_device_i ggml_backend_openmp_device_i = {
    /* .get_name             = */ ggml_backend_openmp_device_get_name,
    /* .get_description      = */ ggml_backend_openmp_device_get_description,
    /* .get_memory           = */ ggml_backend_openmp_device_get_memory,
    /* .get_type             = */ ggml_backend_openmp_device_get_type,
    /* .get_props            = */ ggml_backend_openmp_device_get_props,
    /* .init_backend         = */ ggml_backend_openmp_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_openmp_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_openmp_device_supports_op,
    /* .supports_buft        = */ ggml_backend_openmp_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//
// backend reg interface
//

static const char * ggml_backend_openmp_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "OpenMP";
}

static size_t ggml_backend_openmp_reg_get_device_count(ggml_backend_reg_t reg) {
    // to be implemented (e.g. omp_get_num_devices())
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_openmp_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static struct ggml_backend_device ggml_backend_openmp_device = {
        /* .iface   = */ ggml_backend_openmp_device_i,
        /* .reg     = */ reg,
        /* .context = */ NULL,
    };

    return &ggml_backend_openmp_device;
}

static const struct ggml_backend_reg_i ggml_backend_openmp_reg_i = {
    /* .get_name         = */ ggml_backend_openmp_reg_get_name,
    /* .get_device_count = */ ggml_backend_openmp_reg_get_device_count,
    /* .get_device       = */ ggml_backend_openmp_reg_get_device,
    /* .get_proc_address = */ NULL,
};

ggml_backend_reg_t ggml_backend_openmp_reg(void) {
    static struct ggml_backend_reg ggml_backend_openmp_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_openmp_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_openmp_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_openmp_reg)
