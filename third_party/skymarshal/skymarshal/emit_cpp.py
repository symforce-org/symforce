# mypy: allow-untyped-defs

from __future__ import annotations

import argparse
import copy
import os
import typing as T

from skymarshal import syntax_tree
from skymarshal.emit_helpers import BaseBuilder, Code, EnumBuilder, StructBuilder, render
from skymarshal.language_plugin import SkymarshalLanguage
from skymarshal.syntax_tree import ArrayMember

TYPE_MAP = {
    "string": "std::string",
    "boolean": "bool",
    "byte": "uint8_t",
    "sfixed32": "int32_t",
    "sfixed64": "int64_t",
    "ufixed32": "uint32_t",
    "ufixed64": "uint64_t",
}
FUNC_MAP = {
    "sfixed32": "int32_t",
    "sfixed64": "int64_t",
    "ufixed32": "uint32_t",
    "ufixed64": "uint64_t",
}

INTEGER_TYPES = syntax_tree.INTEGER_TYPES + syntax_tree.PROTOBUF_INTEGER_TYPES
INT64_TYPES = ["int64_t", "uint64_t", "ufixed32", "ufixed64"]


def get_array_type(member, mapped_typename):
    inline_capacity = member.get_inline_capacity()
    if inline_capacity is not None:
        # The array is dynamically sized on the wire but stored inline, with only the first
        # `<length member>` elements meaningful. Struct.inline_capacity_check has already
        # restricted this to a single dimension.
        return f"std::array< {mapped_typename}, {inline_capacity} >"

    parts = []
    for i in range(len(member.dims)):
        if i == len(member.dims) - 1:
            # Booleans need to be contained in a basic_string because std::vector<bool> has the undesirable
            # specialization of being a bitset and thus not addressable. Outer layers do not need this.
            std_type_str = (
                "std::array< "
                if member.is_constant_size()
                else "std::basic_string< "
                if member.type_ref.name == "boolean"
                else "std::vector< "
            )
        else:
            std_type_str = "std::array< " if member.is_constant_size() else "std::vector< "

        parts.append(std_type_str)
    parts.append(mapped_typename)
    # Reverse dimmension order so that we can write them from the inside out
    for dim in reversed(member.dims):
        if member.is_constant_size():
            parts.append(", " + dim.size_str)
        parts.append(" >")
    return "".join(parts)


def declare_member(member, suffix="", const_ref=False):
    mapped_typename = map_to_cpptype(member.type_ref)
    if isinstance(member, ArrayMember):
        type_str = get_array_type(member, mapped_typename)
    else:
        type_str = mapped_typename

    if const_ref:
        type_str = f"const {type_str}&"

    return f"{type_str} {member.name}{suffix}"


def map_to_cpptype(type_ref):
    """Convert certain types to C++ equivalents, pass through everything else"""
    if type_ref.is_primitive_type():
        return TYPE_MAP.get(type_ref.name, type_ref.name)

    # Use the C++ scope operator instead of a dot
    return "::" + type_ref.full_name.replace(".", "::")


def map_to_functype(type_ref):
    """
    Convert specialized protobuf types to C++ equivalents, pass through everything else.
    This is used for picking from the methods defined in lcm_coretypes.h
    """
    if type_ref.is_primitive_type():
        return FUNC_MAP.get(type_ref.name, type_ref.name)


def dim_size_access(dim, array_member=None):
    """Get the size of a single array dimension"""
    if dim.auto_member:
        if array_member:
            return f"this->{array_member.name}.size()"
        return f"v_{dim.size_str}"
    if dim.dynamic:
        return f"this->{dim.size_str}"
    return dim.size_str


class CppBase(BaseBuilder):
    """Base helper for lcm stucts and enums"""

    @property
    def namespace(self):
        return self.package.name

    @property
    def filename(self):
        return f"{os.path.join(self.namespace, self.name)}.hpp"

    @property
    def fullpath(self):
        if self.args.cpp_hpath:
            return os.path.join(self.args.cpp_hpath, self.filename)
        else:
            return self.filename

    @property
    def underscored(self):
        return f"{self.namespace}_{self.name}"

    @property
    def comment(self):
        """The class comment at the top of the defintion"""
        num = len(self._comments)
        if num == 0:
            return ""
        elif num == 1:
            return "\n/// " + self._comments[0]
        else:
            lines = ["/**"]
            for comment in self._comments:
                if comment:
                    lines.append(" * " + comment)
                else:
                    lines.append(" *")
            lines.append(" */")
            return "\n" + "\n".join(lines)

    @property
    def size_t(self) -> str:
        """
        The C++ type to use for buffer size variables
        """
        return "__lcm_buffer_size"


class CppEnum(EnumBuilder, CppBase):
    """Helper class for converting an lcm enum into a C++ class file.

    Because there is no source compatibility constraint, this is easy to do entirely in jinja2
    """

    @property
    def string_cast_type(self):
        """If printing a number, cast int8_t to int16_t otherwise it is treated as a character"""
        storage_name = str(self.storage_type)
        return {"int8_t": "int16_t"}.get(storage_name, storage_name)


class CppInclude:
    def __init__(self, member=None, std=None, prefix=None):
        assert member or std
        self.member = member
        self.std = std
        self.prefix = prefix

    @property
    def relative_path(self):
        if self.std:
            return self.std
        return "{}.hpp".format(
            os.path.join(self.member.type_ref.package_name, self.member.type_ref.name)
        )

    @property
    def absolute_path(self):
        if not self.prefix:
            return self.relative_path
        return os.path.join(self.prefix, self.relative_path)

    @property
    def directive(self):
        name = self.absolute_path
        if self.std is not None:
            return f"#include <{name}>\n"
        # A struct's member types are part of its interface, so it exports their headers.
        return f'#include "{name}"  // IWYU pragma: export\n'

    @property
    def package(self):
        return self.member.type_ref.package_name

    def __hash__(self):
        return hash(self.directive)

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __repr__(self):
        return self.directive


class CppStruct(StructBuilder, CppBase):
    """Helper class for converting a lcm struct into a C++ class file.

    This uses a combination of handwritten generation and jinja2.
    Ideally more would be in jinja2, but I was copying from lcm/lcmgen/emit_cpp.c
    and I wanted the whitespace to match exactly for testing purposes.
    """

    def include_list(self):
        "A list of includes required to compile this class"
        # include header files for other LCM types
        includes = set()
        for member in self.members:
            if isinstance(member, ArrayMember):
                last_dim = member.dims[-1]
                if last_dim.auto_member:
                    includes.add(CppInclude(std="limits"))
                if member.is_constant_size():
                    includes.add(CppInclude(std="array"))
                elif member.get_inline_capacity() is not None:
                    includes.add(CppInclude(std="array"))
                    # The generated capacity checks compare against std::size_t.
                    includes.add(CppInclude(std="cstddef"))
                elif member.type_ref.name == "boolean":
                    includes.add(CppInclude(std="string"))
                    if member.ndim > 1:
                        includes.add(CppInclude(std="vector"))
                else:
                    includes.add(CppInclude(std="vector"))
            if member.type_ref.name == "string":
                includes.add(CppInclude(std="string"))

            include = CppInclude(member=member, prefix=self.args.cpp_include)
            if not member.type_ref.is_primitive_type():
                # This is an lcmtype
                if include.relative_path != self.filename:
                    includes.add(include)
        std_includes = {inc for inc in includes if inc.std}
        lcm_includes = includes - std_includes
        return sorted(std_includes, key=str) + sorted(lcm_includes, key=str)

    def includes(self):
        "The includes required to compile this class as a formatted string."
        includes = self.include_list()
        if not includes:
            return ""
        else:
            return "".join(include.directive for include in includes)

    def declare_members(self):
        "return a list of type declarations for each member"
        code = Code()
        for member in self.members:
            for comment in member.comments:
                code(2, "// %s", comment)
            declaration = declare_member(member)
            needs_default_init = member.type_ref.is_non_string_primitive_type() and (
                not isinstance(member, ArrayMember)
                or member.get_inline_capacity() is not None
                or member.is_constant_size()
            )
            initializer = "{}" if needs_default_init else ""
            code(2, declaration + initializer + ";\n")
        return code.getvalue().rstrip()

    def define_constants(self):
        code = Code()
        for constant in self.constants:
            # emit_comment(f, 2, lc->comment);
            # For integers only, we emit enums instead of static const
            # values because the former can be passed by reference while
            # the latter cannot.
            if constant.type_ref.name in INTEGER_TYPES:
                suffix = "LL" if constant.type_ref.name in INT64_TYPES else ""
                code(
                    2,
                    "enum : %s { %s = %s%s };",
                    map_to_cpptype(constant.type_ref),
                    constant.name,
                    constant.value_str,
                    suffix,
                )
            else:
                mapped_typename = map_to_cpptype(constant.type_ref)
                if self.args.cpp_std not in ("c++98", "c++11"):
                    raise ValueError(f"Invalid C++ std: {self.args.cpp_std}")

                if self.args.cpp_std == "c++11":
                    code(2, "// If you are getting compiler/linker errors saying things like")
                    code(2, "// undefined reference to pkg::type::kConstant,")
                    code(2, "// that's because this isn't technically correct on C++ <17.")
                    code(2, "// Until we find a better solution, you can probably make it go away")
                    code(2, "// with -O2.")
                    code(
                        2,
                        "static constexpr %-8s %s = %s;",
                        mapped_typename,
                        constant.name,
                        constant.value_str,
                    )
                else:
                    code(
                        2,
                        "// If you're using C++11 and are getting compiler errors saying things"
                        " like",
                    )
                    code(
                        2,
                        "// 'constexpr' needed for in-class initialization of static data"
                        " member",
                    )
                    code(
                        2,
                        "// then re-run lcm-gen with '--cpp-std=c++11' to generate code that is",
                    )
                    code(2, "// compliant with C++11")
                    code(
                        2,
                        "static const %-8s %s = %s;",
                        mapped_typename,
                        constant.name,
                        constant.value_str,
                    )
        return code.getvalue().rstrip()

    def constructor_args(self):
        return ",\n".join(declare_member(member, "_arg", const_ref=True) for member in self.members)

    def constructor_specifier(self):
        return "constexpr" if self.struct.literal_type else "inline"

    def initializers(self):
        return ",\n".join("{0}({0}_arg)".format(member.name) for member in self.members)

    def encode_recursive(
        self, code: Code, member: syntax_tree.Member, depth: int, extra_indent: int
    ) -> None:
        indent = extra_indent + 1 + depth
        # primitive array
        if member.ndim == (depth + 1) and member.type_ref.is_non_string_primitive_type():
            dim = member.dims[depth]  # type: ignore[attr-defined]
            code.start(
                indent,
                "tlen = __%s_encode_array(buf, offset + pos, maxlen - pos, &this->%s",
                map_to_functype(member.type_ref),
                member.name,
            )
            for i in range(depth):
                code.add("[a%d]", i)
            code.end("[0], %s);", dim_size_access(dim))

            code(indent, "if(tlen < 0) return tlen; else pos += tlen;")
            # this is the end of the array
            return

        # other, or no arrays
        if depth == member.ndim:
            if member.type_ref.name == "string":
                code.start(
                    indent,
                    "tlen = __string_encode_array(buf, offset + pos, maxlen - pos, &this->%s",
                    member.name,
                )
                for i in range(depth):
                    code.add("[a%d]", i)
                code.end(", 1);")
            else:
                code.start(indent, "tlen = this->%s", member.name)
                for i in range(depth):
                    code.add("[a%d]", i)
                code.end("._encodeNoHash(buf, offset + pos, maxlen - pos);")

            code(indent, "if(tlen < 0) return tlen; else pos += tlen;")
            return

        dim = member.dims[depth]  # type: ignore[attr-defined]

        code(
            indent,
            "for (%s a%d = 0; a%d < %s; a%d++) {",
            self.size_t,
            depth,
            depth,
            dim_size_access(dim),
            depth,
        )

        self.encode_recursive(code, member, depth + 1, extra_indent)

        code(indent, "}")

    def encode_members(self):
        code = Code()
        for member in self.members:
            self.encode_member(code, member)
        return code.getvalue().rstrip()

    def check_inline_capacity(self, code, member, dim, inline_capacity, indent=1):
        """Emit a guard that fails if an #inline_capacity array's length exceeds its storage.

        The length is cast to std::size_t so that a negative one (the length member may be a
        signed type) is rejected by the same comparison rather than sneaking under the bound.
        """
        code(
            indent,
            "if(static_cast<std::size_t>(%s) > %d) return -1;",
            dim_size_access(dim),
            inline_capacity,
        )

    def encode_member(self, code, member, virtual=False):
        if isinstance(member, ArrayMember):
            last_dim = member.dims[-1]

            inline_capacity = member.get_inline_capacity()
            if inline_capacity is not None:
                # Only the first `<length member>` elements are stored, so a length past the
                # capacity has nothing behind it to encode. Refuse rather than read past the end.
                self.check_inline_capacity(code, member, last_dim, inline_capacity)

            if last_dim.auto_member:
                # If the inner-most dimension of the array is dynamic size and based on a primitive
                # type, check that the size of the array to encode can be represented by this type's
                # max value. If not, return -1 to indicate error.
                code(1,
                     "if(%s > static_cast<std::size_t>(std::numeric_limits<%s>::max())) return -1;",
                     dim_size_access(last_dim, member),
                     map_to_cpptype(last_dim.auto_member.type_ref)
                )
                code(
                    1,
                    "%s %s = %s;",
                    map_to_cpptype(last_dim.auto_member.type_ref),
                    dim_size_access(last_dim),
                    dim_size_access(last_dim, member),
                )
                self.encode_member(code, last_dim.auto_member, virtual=True)

            # for non-string primitive types with variable size final
            # dimension, add an optimization to only call the primitive encode
            # functions only if the final dimension size is non-zero.
            if member.type_ref.is_non_string_primitive_type() and last_dim.dynamic:
                code(1, "if(%s > 0) {", dim_size_access(last_dim))
                self.encode_recursive(code, member, 0, 1)
                code(1, "}")
            else:
                self.encode_recursive(code, member, 0, 0)

        else:
            if member.type_ref.is_primitive_type():
                if member.type_ref.name == "string":
                    code(
                        1,
                        "tlen = __string_encode_array(buf, offset + pos, maxlen - pos,"
                        " &this->%s, 1);",
                        member.name,
                    )
                else:
                    size_str = ("v_%s" if virtual else "this->%s") % member.name
                    code(
                        1,
                        "tlen = __%s_encode_array(buf, offset + pos, maxlen - pos, &%s, 1);",
                        map_to_functype(member.type_ref),
                        size_str,
                    )
                code(1, "if(tlen < 0) return tlen; else pos += tlen;")
            else:
                self.encode_recursive(code, member, 0, 0)
        code(0, "")

    def has_complex_members(self):
        for member in self.members:
            if not member.type_ref.is_primitive_type():
                return True
        return False

    def compute_hash(self):
        hash_calls = []
        for member in self.members:
            if not member.type_ref.is_primitive_type():
                scoped_name = map_to_cpptype(member.type_ref)
                hash_calls.append(f"{scoped_name}::_computeHash(&cp)")
        return " +\n         ".join(hash_calls)

    def encoded_size(self):
        if len(self.members) == 0:
            return "    return 0;"

        code = Code()
        code(1, f"{self.size_t} enc_size = 0;")
        for member in self.members:
            self.encoded_size_member(code, member)

        code(1, "return enc_size;")
        return code.getvalue().rstrip()

    def encoded_size_member(self, code, member):
        if member.ndim > 0:
            for dim in member.dims:
                if dim.auto_member:
                    self.encoded_size_member(code, dim.auto_member)

        if member.type_ref.is_non_string_primitive_type():
            code.start(1, "enc_size += ")

            if member.ndim > 0:
                for i in range(member.ndim - 1):
                    dim = member.dims[i]
                    code.add("%s * ", dim_size_access(dim))
                dim = member.dims[-1]
                code.end(
                    "__%s_encoded_array_size(NULL, %s);",
                    map_to_functype(member.type_ref),
                    dim_size_access(dim, member),
                )
            else:
                code.end("__%s_encoded_array_size(NULL, 1);", map_to_functype(member.type_ref))
        else:
            for i in range(member.ndim):
                dim = member.dims[i]
                code(
                    1 + i,
                    "for (%s a%d = 0; a%d < %s; a%d++) {",
                    self.size_t,
                    i,
                    i,
                    dim_size_access(dim, member),
                    i,
                )
            code.start(member.ndim + 1, "enc_size += this->%s", member.name)
            for i in range(member.ndim):
                code.add("[a%d]", i)
            if member.type_ref.name == "string":
                code.end(".size() + 4 + 1;")
            else:
                code.end("._getEncodedSizeNoHash();")
            for i in range(member.ndim, 0, -1):
                code(i, "}")

    def decode_recursive(self, code, member, depth):
        # primitive array
        if depth + 1 == member.ndim and member.type_ref.is_non_string_primitive_type():
            dim = member.dims[depth]

            decode_indent = 1 + depth

            if not member.is_constant_size():
                inline_capacity = member.get_inline_capacity()
                if inline_capacity is not None:
                    # Inline storage cannot grow, so a longer message is rejected, not truncated.
                    self.check_inline_capacity(code, member, dim, inline_capacity, 1 + depth)
                else:
                    code.start(1 + depth, "this->%s", member.name)
                    for i in range(depth):
                        code.add("[a%d]", i)
                    code.end(".resize(%s);", dim_size_access(dim))

                code(1 + depth, "if(%s) {", dim_size_access(dim))

                decode_indent += 1

            code.start(
                decode_indent,
                "tlen = __%s_decode_array(buf, offset + pos, maxlen - pos, &this->%s",
                map_to_functype(member.type_ref),
                member.name,
            )

            for i in range(depth):
                code.add("[a%d]", i)

            code.end("[0], %s);", dim_size_access(dim))
            code(decode_indent, "if(tlen < 0) return tlen; else pos += tlen;")

            if not member.is_constant_size():
                code(1 + depth, "}")

        elif depth == member.ndim:
            if member.type_ref.name == "string":
                code(1 + depth, "int32_t __elem_len;")
                code(
                    1 + depth,
                    "tlen = __int32_t_decode_array(buf, offset + pos, maxlen - pos,"
                    " &__elem_len, 1);",
                )
                code(1 + depth, "if(tlen < 0) return tlen; else pos += tlen;")
                code(1 + depth, "if(__elem_len > maxlen - pos) return -1;")
                code.start(1 + depth, "this->%s", member.name)
                for i in range(depth):
                    code.add("[a%d]", i)
                code.end(".assign(((const char*)buf) + offset + pos, __elem_len -  1);")
                code(1 + depth, "pos += __elem_len;")
            else:
                code.start(1 + depth, "tlen = this->%s", member.name)
                for i in range(depth):
                    code.add("[a%d]", i)
                code.end("._decodeNoHash(buf, offset + pos, maxlen - pos);")
                code(1 + depth, "if(tlen < 0) return tlen; else pos += tlen;")
        else:
            dim = member.dims[depth]
            if not member.is_constant_size():
                inline_capacity = member.get_inline_capacity()
                if inline_capacity is not None:
                    # Inline storage cannot grow, so a longer message is rejected, not truncated.
                    self.check_inline_capacity(code, member, dim, inline_capacity, 1 + depth)
                else:
                    code.start(1 + depth, "this->%s", member.name)
                    for i in range(depth):
                        code.add("[a%d]", i)
                    code.end(".resize(%s);", dim_size_access(dim))

            code(
                1 + depth,
                "for (%s a%d = 0; a%d < %s; a%d++) {",
                self.size_t,
                depth,
                depth,
                dim_size_access(dim),
                depth,
            )

            self.decode_recursive(code, member, depth + 1)

            code(1 + depth, "}")

    def decode_members(self):
        code = Code()
        for member in self.members:
            self.decode_member(code, member)
        return code.getvalue().rstrip()

    def decode_member(self, code, member, virtual=False):
        if member.ndim > 0:
            for dim in member.dims:
                if dim.auto_member:
                    code(
                        1, "%s %s;", map_to_cpptype(dim.auto_member.type_ref), dim_size_access(dim)
                    )
                    self.decode_member(code, dim.auto_member, virtual=True)

        if 0 == member.ndim and member.type_ref.is_primitive_type():
            if member.type_ref.name == "string":
                code(1, "int32_t __%s_len__;", member.name)
                code(
                    1,
                    "tlen = __int32_t_decode_array(buf, offset + pos, maxlen - pos,"
                    " &__%s_len__, 1);",
                    member.name,
                )
                code(1, "if(tlen < 0) return tlen; else pos += tlen;")
                code(1, "if(__%s_len__ > maxlen - pos) return -1;", member.name)
                code(
                    1,
                    "this->%s.assign(((const char*)buf) + offset + pos, __%s_len__ - 1);",
                    member.name,
                    member.name,
                )
                code(1, "pos += __%s_len__;", member.name)
            else:
                size_str = ("v_%s" if virtual else "this->%s") % member.name
                code(
                    1,
                    "tlen = __%s_decode_array(buf, offset + pos, maxlen - pos, &%s, 1);",
                    map_to_functype(member.type_ref),
                    size_str,
                )
                code(1, "if(tlen < 0) return tlen; else pos += tlen;")

        else:
            self.decode_recursive(code, member, 0)
        code(0, "")

    @property
    def cpp_display_everywhere(self):
        return any(notation.name == "#cpp_display_everywhere" for notation in self.struct.notations)

    @property
    def cpp_no_display(self):
        return any(notation.name == "#cpp_no_display" for notation in self.struct.notations)

    @property
    def cpp_no_print_helpers(self):
        return any(notation.name == "#cpp_no_print_helpers" for notation in self.struct.notations)


class SkymarshalCpp(SkymarshalLanguage):
    @classmethod
    def add_args(cls, parser):
        parser.add_argument("--cpp", action="store_true", help="generate bindings for cpp")
        parser.add_argument(
            "--cpp-package-prefix", default=None, help="override package-prefix for cpp only"
        )
        parser.add_argument("--cpp-std", default="c++11", help="C++ standard(c++98, c++11)")
        parser.add_argument("--cpp-hpath", help="Location for .hpp files")
        parser.add_argument("--cpp-include", help="Generated #include lines reference this folder")
        parser.add_argument(
            "--cpp-forward",
            action="store_true",
            help="Generates forward-declarations in {module}_fwd.hpp",
        )
        parser.add_argument(
            "--cpp-aggregate", action="store_true", help="Generates aggregate {module}.hpp"
        )
        parser.add_argument(
            "--cpp-no-operators",
            action="store_true",  # TODO(jeff): use for enums?
            help="Exclude operators and member constructor for structs",
        )
        parser.add_argument(
            "--cpp-no-print-helpers",
            action="store_true",
            help="Exclud show_fields and translate_fields print helpers methods",
        )

    @classmethod
    def create_files(
        cls,
        packages: T.Iterable[syntax_tree.Package],
        args: argparse.Namespace,
    ) -> T.Dict[str, T.Union[str, bytes]]:
        """Turn a list of lcm packages into C++ bindings for each struct.

        @param packages: the list of syntax_tree.Package objects
        @param args: the parsed command-line options for lcmgen

        Returns: a map from filename to header file content.
        """
        if not args.cpp:
            return {}

        if args.cpp_package_prefix is not None:
            args = copy.copy(args)
            args.package_prefix = args.cpp_package_prefix

        file_map = {}
        for package in packages:
            for struct in package.struct_definitions:
                cppclass: T.Union[CppStruct, CppEnum] = CppStruct(package, struct, args)
                file_map[cppclass.fullpath] = render(
                    "lcmtype.hpp.template",
                    lcmtype=cppclass,
                    is_array_member=lambda member: isinstance(member, ArrayMember),
                    array_type_str=lambda member: get_array_type(
                        member, map_to_cpptype(member.type_ref)
                    ),
                    size_t=cppclass.size_t,
                )
            for enum in package.enum_definitions:
                cppclass = CppEnum(package, enum, args)
                file_map[cppclass.fullpath] = render(
                    "enumtype.hpp.template", enumtype=cppclass, size_t=cppclass.size_t
                )

            type_names = sorted(
                type_definition.name for type_definition in package.type_definitions.values()
            )

            if args.cpp_aggregate:
                path = os.path.join(args.cpp_hpath, package.name + ".hpp")
                file_map[path] = render(
                    "aggregate.hpp.template", package_name=package.name, type_names=type_names
                )

            if args.cpp_forward:
                path = os.path.join(args.cpp_hpath, package.name + "_fwd.hpp")
                file_map[path] = render(
                    "forward.hpp.template", package_name=package.name, type_names=type_names
                )

        return file_map
