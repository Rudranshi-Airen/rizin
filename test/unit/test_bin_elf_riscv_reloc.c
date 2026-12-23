// SPDX-FileCopyrightText: 2026 Rudranshi Airen <rudranshiairen22@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only

#include <rz_bin.h>
#include <rz_endian.h>
#include "minunit.h"

#define ELF_ET_REL               1
#define ELF_EM_RISCV             243
#define ELF_SHT_PROGBITS         1
#define ELF_SHT_SYMTAB           2
#define ELF_SHT_STRTAB           3
#define ELF_SHT_RELA             4
#define ELF_SHF_WRITE            0x1
#define ELF_SHF_ALLOC            0x2
#define ELF_SHF_EXECINSTR        0x4
#define ELF_SHF_INFO_LINK        0x40
#define ELF_R_RISCV_PCREL_HI20   23
#define ELF_R_RISCV_PCREL_LO12_I 24
#define ELF_R_RISCV_PCREL_LO12_S 25

static inline ut32 riscv_extract_u_imm(ut32 insn) {
	return (insn >> 12) & 0xfffff;
}

static inline ut32 riscv_extract_i_imm(ut32 insn) {
	return (insn >> 20) & 0xfff;
}

static inline ut32 riscv_extract_s_imm(ut32 insn) {
	return (((insn >> 25) & 0x7f) << 5) | ((insn >> 7) & 0x1f);
}

static void elf64_set_shdr(ut8 *buf, ut32 off, ut32 name, ut32 type, ut64 flags,
	ut64 addr, ut64 sh_off, ut64 size, ut32 link, ut32 info, ut64 align, ut64 entsize) {
	rz_write_le32(buf + off + 0, name);
	rz_write_le32(buf + off + 4, type);
	rz_write_le64(buf + off + 8, flags);
	rz_write_le64(buf + off + 16, addr);
	rz_write_le64(buf + off + 24, sh_off);
	rz_write_le64(buf + off + 32, size);
	rz_write_le32(buf + off + 40, link);
	rz_write_le32(buf + off + 44, info);
	rz_write_le64(buf + off + 48, align);
	rz_write_le64(buf + off + 56, entsize);
}

static void elf64_set_sym(ut8 *buf, ut32 off, ut32 name, ut8 info, ut16 shndx, ut64 value, ut64 size) {
	rz_write_le32(buf + off + 0, name);
	buf[off + 4] = info;
	buf[off + 5] = 0;
	rz_write_le16(buf + off + 6, shndx);
	rz_write_le64(buf + off + 8, value);
	rz_write_le64(buf + off + 16, size);
}

static void elf64_set_rela(ut8 *buf, ut32 off, ut64 r_offset, ut32 sym, ut32 type, st64 addend) {
	rz_write_le64(buf + off + 0, r_offset);
	rz_write_le64(buf + off + 8, ((ut64)sym << 32) | type);
	rz_write_le64(buf + off + 16, (ut64)addend);
}

static RzBuffer *find_patched_vfile_buf(RzBinObject *o) {
	RzBinVirtualFile *vf = rz_bin_object_get_virtual_file(o, "patched");
	return vf ? vf->buf : NULL;
}

static ut8 *build_riscv64_pcrel_elf(bool lo12_before_hi20, size_t *out_size) {
	const size_t total_size = 0x520;
	ut8 *buf = calloc(1, total_size);
	if (!buf) {
		return NULL;
	}

	// ELF64 header
	buf[0] = 0x7f;
	buf[1] = 'E';
	buf[2] = 'L';
	buf[3] = 'F';
	buf[4] = 2; // ELFCLASS64
	buf[5] = 1; // ELFDATA2LSB
	buf[6] = 1; // EV_CURRENT
	rz_write_le16(buf + 16, ELF_ET_REL);
	rz_write_le16(buf + 18, ELF_EM_RISCV);
	rz_write_le32(buf + 20, 1);
	rz_write_le64(buf + 40, 0x360); // e_shoff
	rz_write_le16(buf + 52, 64); // e_ehsize
	rz_write_le16(buf + 58, 64); // e_shentsize
	rz_write_le16(buf + 60, 7); // e_shnum
	rz_write_le16(buf + 62, 3); // e_shstrndx

	// .text at 0x040 (24 bytes):
	// 0x00: .L0: auipc a0, 0
	// 0x04:      nop
	// 0x08:      lw    a0, 0(a0)
	// 0x0c:      sw    a1, 0(a0)
	// 0x10: .L1: auipc a2, 0
	// 0x14:      addi  a2, a2, 0
	rz_write_le32(buf + 0x040, 0x00000517);
	rz_write_le32(buf + 0x044, 0x00000013);
	rz_write_le32(buf + 0x048, 0x00052503);
	rz_write_le32(buf + 0x04c, 0x00b52023);
	rz_write_le32(buf + 0x050, 0x00000617);
	rz_write_le32(buf + 0x054, 0x00060613);

	// .shstrtab at 0x110
	static const char shstrtab[] = "\0.text\0.data\0.shstrtab\0.strtab\0.symtab\0.rela.text";
	memcpy(buf + 0x110, shstrtab, sizeof(shstrtab));

	// .strtab at 0x160
	static const char strtab[] = "\0.L0\0sym_near\0sym_far";
	memcpy(buf + 0x160, strtab, sizeof(strtab));

	// .symtab at 0x190 (5 entries * 24 bytes)
	// 1: .text section symbol (STB_LOCAL | STT_SECTION = 3)
	elf64_set_sym(buf, 0x190 + 24 * 1, 0, 3, 1, 0, 0);
	// 2: .L0 at .text + 0x0 (STB_LOCAL | STT_NOTYPE = 0)
	elf64_set_sym(buf, 0x190 + 24 * 2, 1, 0, 1, 0, 0);
	// 3: sym_near at .data + 0x0 -> vaddr 0x08000100 (STB_GLOBAL | STT_OBJECT = 0x11)
	elf64_set_sym(buf, 0x190 + 24 * 3, 5, 0x11, 2, 0, 4);
	// 4: sym_far at .data + 0x810 -> vaddr 0x08000910 (delta from 0x08000050 is 0x8c0)
	elf64_set_sym(buf, 0x190 + 24 * 4, 14, 0x11, 2, 0x810, 4);

	// .rela.text at 0x240 (5 entries * 24 bytes)
	if (!lo12_before_hi20) {
		elf64_set_rela(buf, 0x240 + 24 * 0, 0x00, 3, ELF_R_RISCV_PCREL_HI20, 4); // delta = 0x100 + 4 - 0x40 = 0xc4
		elf64_set_rela(buf, 0x240 + 24 * 1, 0x08, 2, ELF_R_RISCV_PCREL_LO12_I, 0);
		elf64_set_rela(buf, 0x240 + 24 * 2, 0x0c, 2, ELF_R_RISCV_PCREL_LO12_S, 0);
		elf64_set_rela(buf, 0x240 + 24 * 3, 0x10, 4, ELF_R_RISCV_PCREL_HI20, 0); // delta = 0x910 - 0x50 = 0x8c0
		elf64_set_rela(buf, 0x240 + 24 * 4, 0x14, 1, ELF_R_RISCV_PCREL_LO12_I, 0x10); // .text + 0x10
	} else {
		elf64_set_rela(buf, 0x240 + 24 * 0, 0x08, 2, ELF_R_RISCV_PCREL_LO12_I, 0);
		elf64_set_rela(buf, 0x240 + 24 * 1, 0x0c, 2, ELF_R_RISCV_PCREL_LO12_S, 0);
		elf64_set_rela(buf, 0x240 + 24 * 2, 0x00, 3, ELF_R_RISCV_PCREL_HI20, 4);
		elf64_set_rela(buf, 0x240 + 24 * 3, 0x14, 1, ELF_R_RISCV_PCREL_LO12_I, 0x10);
		elf64_set_rela(buf, 0x240 + 24 * 4, 0x10, 4, ELF_R_RISCV_PCREL_HI20, 0);
	}

	// Section headers at 0x360 (7 * 64 = 0x1c0 -> ends at 0x520)
	elf64_set_shdr(buf, 0x360 + 64 * 1, 1, ELF_SHT_PROGBITS, ELF_SHF_ALLOC | ELF_SHF_EXECINSTR, 0, 0x040, 24, 0, 0, 4, 0);
	elf64_set_shdr(buf, 0x360 + 64 * 2, 7, ELF_SHT_PROGBITS, ELF_SHF_WRITE | ELF_SHF_ALLOC, 0, 0x100, 8, 0, 0, 4, 0);
	elf64_set_shdr(buf, 0x360 + 64 * 3, 13, ELF_SHT_STRTAB, 0, 0, 0x110, sizeof(shstrtab), 0, 0, 1, 0);
	elf64_set_shdr(buf, 0x360 + 64 * 4, 23, ELF_SHT_STRTAB, 0, 0, 0x160, sizeof(strtab), 0, 0, 1, 0);
	elf64_set_shdr(buf, 0x360 + 64 * 5, 31, ELF_SHT_SYMTAB, 0, 0, 0x190, 5 * 24, 4, 3, 8, 24);
	elf64_set_shdr(buf, 0x360 + 64 * 6, 39, ELF_SHT_RELA, ELF_SHF_INFO_LINK, 0, 0x240, 5 * 24, 5, 1, 8, 24);

	*out_size = total_size;
	return buf;
}

static bool check_riscv64_pcrel(bool lo12_before_hi20) {
	size_t size = 0;
	ut8 *data = build_riscv64_pcrel_elf(lo12_before_hi20, &size);
	mu_assert_notnull(data, "elf64 buffer allocation");
	RzBuffer *buf = rz_buf_new_with_bytes(data, size);
	free(data);
	mu_assert_notnull(buf, "rz_buf");

	RzBin *bin = rz_bin_new();
	mu_assert_notnull(bin, "rz_bin");
	RzBinOptions opt;
	rz_bin_options_init(&opt, 0, 0x08000000, 0, true);
	opt.filename = "riscv64_pcrel.o";
	RzBinFile *bf = rz_bin_open_buf(bin, buf, &opt);
	mu_assert_notnull(bf, "elf64 open");
	mu_assert_notnull(bf->o, "elf64 object");

	RzBuffer *patched = find_patched_vfile_buf(bf->o);
	mu_assert_notnull(patched, "relocs-patches virtual file");

	ut32 insn = 0;
	mu_assert_true(rz_buf_read_le32_at(patched, 0x040, &insn), "read auipc .L0");
	mu_assert_eq(riscv_extract_u_imm(insn), 0, "HI20 imm for delta 0xc4");

	mu_assert_true(rz_buf_read_le32_at(patched, 0x048, &insn), "read lw");
	mu_assert_eq(riscv_extract_i_imm(insn), 0xc4, "PCREL_LO12_I uses paired HI20 delta");

	mu_assert_true(rz_buf_read_le32_at(patched, 0x04c, &insn), "read sw");
	mu_assert_eq(riscv_extract_s_imm(insn), 0xc4, "PCREL_LO12_S uses paired HI20 delta");

	mu_assert_true(rz_buf_read_le32_at(patched, 0x050, &insn), "read auipc .L1");
	mu_assert_eq(riscv_extract_u_imm(insn), 1, "HI20 imm for delta 0x8c0 carries sign bit");

	mu_assert_true(rz_buf_read_le32_at(patched, 0x054, &insn), "read addi");
	mu_assert_eq(riscv_extract_i_imm(insn), 0x8c0, "PCREL_LO12_I with section+addend uses paired HI20 delta");

	rz_bin_free(bin);
	rz_buf_free(buf);
	mu_end;
}

static bool test_riscv64_pcrel_lo12(void) {
	return check_riscv64_pcrel(false);
}

static bool test_riscv64_pcrel_lo12_before_hi20(void) {
	return check_riscv64_pcrel(true);
}

static void elf32_set_shdr(ut8 *buf, ut32 off, ut32 name, ut32 type, ut32 flags,
	ut32 addr, ut32 sh_off, ut32 size, ut32 link, ut32 info, ut32 align, ut32 entsize) {
	rz_write_le32(buf + off + 0, name);
	rz_write_le32(buf + off + 4, type);
	rz_write_le32(buf + off + 8, flags);
	rz_write_le32(buf + off + 12, addr);
	rz_write_le32(buf + off + 16, sh_off);
	rz_write_le32(buf + off + 20, size);
	rz_write_le32(buf + off + 24, link);
	rz_write_le32(buf + off + 28, info);
	rz_write_le32(buf + off + 32, align);
	rz_write_le32(buf + off + 36, entsize);
}

static void elf32_set_sym(ut8 *buf, ut32 off, ut32 name, ut32 value, ut32 size, ut8 info, ut16 shndx) {
	rz_write_le32(buf + off + 0, name);
	rz_write_le32(buf + off + 4, value);
	rz_write_le32(buf + off + 8, size);
	buf[off + 12] = info;
	buf[off + 13] = 0;
	rz_write_le16(buf + off + 14, shndx);
}

static void elf32_set_rela(ut8 *buf, ut32 off, ut32 r_offset, ut32 sym, ut32 type, st32 addend) {
	rz_write_le32(buf + off + 0, r_offset);
	rz_write_le32(buf + off + 4, (sym << 8) | (type & 0xff));
	rz_write_le32(buf + off + 8, (ut32)addend);
}

static bool test_riscv32_pcrel_lo12(void) {
	const size_t total_size = 0x380;
	ut8 *data = calloc(1, total_size);
	mu_assert_notnull(data, "elf32 buffer allocation");

	// ELF32 header (52 bytes)
	data[0] = 0x7f;
	data[1] = 'E';
	data[2] = 'L';
	data[3] = 'F';
	data[4] = 1; // ELFCLASS32
	data[5] = 1; // ELFDATA2LSB
	data[6] = 1; // EV_CURRENT
	rz_write_le16(data + 16, ELF_ET_REL);
	rz_write_le16(data + 18, ELF_EM_RISCV);
	rz_write_le32(data + 20, 1);
	rz_write_le32(data + 32, 0x260); // e_shoff
	rz_write_le16(data + 40, 52); // e_ehsize
	rz_write_le16(data + 46, 40); // e_shentsize
	rz_write_le16(data + 48, 7); // e_shnum
	rz_write_le16(data + 50, 3); // e_shstrndx

	// .text at 0x034 (16 bytes)
	rz_write_le32(data + 0x034, 0x00000517); // auipc a0, 0
	rz_write_le32(data + 0x038, 0x00000013); // nop
	rz_write_le32(data + 0x03c, 0x00052503); // lw a0, 0(a0)
	rz_write_le32(data + 0x040, 0x00b52023); // sw a1, 0(a0)

	// .shstrtab at 0x110
	static const char shstrtab[] = "\0.text\0.data\0.shstrtab\0.strtab\0.symtab\0.rela.text";
	memcpy(data + 0x110, shstrtab, sizeof(shstrtab));

	// .strtab at 0x160
	static const char strtab[] = "\0.L0\0sym";
	memcpy(data + 0x160, strtab, sizeof(strtab));

	// .symtab at 0x190 (3 entries * 16 bytes)
	elf32_set_sym(data, 0x190 + 16 * 1, 1, 0, 0, 0, 1); // .L0 at .text + 0
	elf32_set_sym(data, 0x190 + 16 * 2, 5, 0, 4, 0x11, 2); // sym at .data + 0 (0x08000100)

	// .rela.text at 0x200 (3 entries * 12 bytes)
	// delta = 0x100 - 0x34 = 0xcc
	elf32_set_rela(data, 0x200 + 12 * 0, 0x00, 2, ELF_R_RISCV_PCREL_HI20, 0);
	elf32_set_rela(data, 0x200 + 12 * 1, 0x08, 1, ELF_R_RISCV_PCREL_LO12_I, 0);
	elf32_set_rela(data, 0x200 + 12 * 2, 0x0c, 1, ELF_R_RISCV_PCREL_LO12_S, 0);

	// Section headers at 0x260 (7 * 40 = 0x118 -> ends at 0x378)
	elf32_set_shdr(data, 0x260 + 40 * 1, 1, ELF_SHT_PROGBITS, ELF_SHF_ALLOC | ELF_SHF_EXECINSTR, 0, 0x034, 16, 0, 0, 4, 0);
	elf32_set_shdr(data, 0x260 + 40 * 2, 7, ELF_SHT_PROGBITS, ELF_SHF_WRITE | ELF_SHF_ALLOC, 0, 0x100, 8, 0, 0, 4, 0);
	elf32_set_shdr(data, 0x260 + 40 * 3, 13, ELF_SHT_STRTAB, 0, 0, 0x110, sizeof(shstrtab), 0, 0, 1, 0);
	elf32_set_shdr(data, 0x260 + 40 * 4, 23, ELF_SHT_STRTAB, 0, 0, 0x160, sizeof(strtab), 0, 0, 1, 0);
	elf32_set_shdr(data, 0x260 + 40 * 5, 31, ELF_SHT_SYMTAB, 0, 0, 0x190, 3 * 16, 4, 2, 4, 16);
	elf32_set_shdr(data, 0x260 + 40 * 6, 39, ELF_SHT_RELA, ELF_SHF_INFO_LINK, 0, 0x200, 3 * 12, 5, 1, 4, 12);

	RzBuffer *buf = rz_buf_new_with_bytes(data, total_size);
	free(data);
	mu_assert_notnull(buf, "rz_buf");

	RzBin *bin = rz_bin_new();
	mu_assert_notnull(bin, "rz_bin");
	RzBinOptions opt;
	rz_bin_options_init(&opt, 0, 0x08000000, 0, true);
	opt.filename = "riscv32_pcrel.o";
	RzBinFile *bf = rz_bin_open_buf(bin, buf, &opt);
	mu_assert_notnull(bf, "elf32 open");
	mu_assert_notnull(bf->o, "elf32 object");

	RzBuffer *patched = find_patched_vfile_buf(bf->o);
	mu_assert_notnull(patched, "relocs-patches virtual file");

	ut32 insn = 0;
	mu_assert_true(rz_buf_read_le32_at(patched, 0x03c, &insn), "read lw");
	mu_assert_eq(riscv_extract_i_imm(insn), 0xcc, "32-bit PCREL_LO12_I uses paired HI20 delta");

	mu_assert_true(rz_buf_read_le32_at(patched, 0x040, &insn), "read sw");
	mu_assert_eq(riscv_extract_s_imm(insn), 0xcc, "32-bit PCREL_LO12_S uses paired HI20 delta");

	rz_bin_free(bin);
	rz_buf_free(buf);
	mu_end;
}

int all_tests(void) {
	mu_run_test(test_riscv64_pcrel_lo12);
	mu_run_test(test_riscv64_pcrel_lo12_before_hi20);
	mu_run_test(test_riscv32_pcrel_lo12);
	return tests_passed != tests_run;
}

mu_main(all_tests)
