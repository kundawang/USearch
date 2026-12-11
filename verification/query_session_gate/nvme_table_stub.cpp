/**
 *  @file verification/query_session_gate/nvme_table_stub.cpp
 *  @brief Supplies the optional NVMe residency table symbols the RAM-only gate link lacks.
 *
 *  The gate links the C ABI punned objects and the RAM variant tables directly (see the gate
 *  CMakeLists). `dense_index.cpp`'s residency-dispatch and reshard bodies reference the NVMe
 *  verb tables `dense_class_tables<nvme_k, <cpu_class>>::find`, whose real definitions live in
 *  `src/dense/nvme_variants_*.cpp`. Those NVMe translation units fail to instantiate under the
 *  GCC versions shipped with the fixed WSL image for this baseline snapshot (a pre-existing engine
 *  compiler incompatibility deep in the NVMe verb-table conversion, unrelated to the query
 *  session), and the gate exercises the host RAM path only.
 *
 *  This file defines the exact Itanium-mangled `find` symbols for every CPU class the
 *  multiversioned dispatch can name, each as a static-table lookup returning null. `find` is a
 *  static member with one enum argument and a pointer return, so a plain free function with the
 *  GCC `asm` label carrying the mangled name is ABI-identical and needs no engine headers. Nothing
 *  in the RAM gate path calls these symbols; the end-to-end gate run proves every symbol the
 *  tested paths need is the real one.
 */

#if defined(__GNUC__)

// _ZN18dense_class_tablesIL20vendored_residency_t1EL11cpu_class_t<N>EE4findE10nk_dtype_t
//   == dense_class_tables<(vendored_residency_t)1 /* nvme_k */,
//                         (cpu_class_t)<N>>::find(nk_dtype_t)
#define QSG_NVME_TABLE_STUB(N)                                                                      \
    extern "C" void* qsg_nvme_table_find_stub_##N(int nk_dtype) noexcept                            \
        __asm__("_ZN18dense_class_tablesIL20vendored_residency_t1EL11cpu_class_t" #N              \
                "EE4findE10nk_dtype_t");                                                            \
    void* qsg_nvme_table_find_stub_##N(int /*nk_dtype*/) noexcept { return nullptr; }

QSG_NVME_TABLE_STUB(1)  // serial
QSG_NVME_TABLE_STUB(2)  // monoversioned
QSG_NVME_TABLE_STUB(3)  // intel_haswell
QSG_NVME_TABLE_STUB(4)  // intel_sierra
QSG_NVME_TABLE_STUB(5)  // intel_skylake
QSG_NVME_TABLE_STUB(6)  // intel_icelake
QSG_NVME_TABLE_STUB(7)  // amd_genoa
QSG_NVME_TABLE_STUB(8)  // intel_sapphire
QSG_NVME_TABLE_STUB(9)  // intel_granite
QSG_NVME_TABLE_STUB(10) // intel_diamond
QSG_NVME_TABLE_STUB(12) // aws_g2
QSG_NVME_TABLE_STUB(13) // apple_m2
QSG_NVME_TABLE_STUB(14) // apple_m4
QSG_NVME_TABLE_STUB(15) // aws_g5
QSG_NVME_TABLE_STUB(16) // nvidia_vera
QSG_NVME_TABLE_STUB(17) // alibaba_c930
QSG_NVME_TABLE_STUB(18) // ibm_power10

#undef QSG_NVME_TABLE_STUB

#endif
