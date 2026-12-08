//
//  Copyright (c) Microsoft Corporation. All rights reserved.
//
//  WinDbg JavaScript extension for inspecting the xbmap volume mapping state.
//
//  Load with:
//
//      .scriptload <path>\xbmap.js
//
//  Commands:
//
//      !xbmreg     Dump the registered symbol tables (the mapping blob).
//      !xbmvol     Dump the volume table and its binding state.
//

"use strict";

//
//  Symbol table flags, mirrored from maptbl.h.
//

const SYMBOL_TABLE_INITIALIZED = 0x00000001;
const SYMBOL_TABLE_REGISTRY = 0x00000002;
const SYMBOL_TABLE_FILE = 0x00000004;

const SYMBOL_OFFSET_UNUSED = 0xFFFFFFFF;

//
//  Instance flags, mirrored from xbmap.h.
//

const XBM_INSTANCE_FLAG_TORN_DOWN = 0x00000001;
const XBM_INSTANCE_FLAG_REPARSE_MODE = 0x00000002;
const XBM_INSTANCE_FLAG_DEFERRED_BIND = 0x00000004;

function log(text)
{
    host.diagnostics.debugLog(text + "\n");
}

function isNullAddress(address)
{
    return address === undefined || address.compareTo(0) == 0;
}

//
//  The targetLocation of a typed object is a Location, not an Int64, so it
//  supports neither compareTo nor a radix argument to toString. Project it
//  down to its address for both uses.
//

function addressOf(object)
{
    return object.targetLocation.address;
}

function hex(address)
{
    return "0x" + address.toString(16);
}

function globals()
{
    const address = host.getModuleSymbolAddress("xbmap", "XbmData");
    return host.createTypedObject(address, "xbmap", "_XBM_GLOBAL_DATA");
}

function readUnicodeString(string)
{
    if (string.Length == 0 || isNullAddress(string.Buffer.address)) {
        return "";
    }

    return host.memory.readWideString(string.Buffer.address, string.Length / 2);
}

function flagsToString(flags, map)
{
    const names = [];

    for (const name in map) {
        if (flags & map[name]) {
            names.push(name);
        }
    }

    return names.length == 0 ? "none" : names.join("|");
}

//
//  Symbol blob accessors, mirroring the XbpGet* helpers in maptbl.c. The
//  descriptor header lives at DescriptorTable->Data[0], and string offsets
//  are relative to StringTable->Data[0].
//

function symbolHeader(symbolTable)
{
    return host.createTypedObject(symbolTable.DescriptorTable.Data.address,
                                  "xbmap",
                                  "_SYMBOL_TABLE_HEADER");
}

function symbolString(symbolTable, offset)
{
    if (offset == SYMBOL_OFFSET_UNUSED) {
        return "<unused>";
    }

    return host.memory.readWideString(
               symbolTable.StringTable.Data.address.add(offset));
}

function* walkVolumeDescriptors(symbolTable)
{
    const header = symbolHeader(symbolTable);
    const headerType = host.getModuleType("xbmap", "_SYMBOL_TABLE_HEADER");
    const volumeType = host.getModuleType("xbmap", "_SYMBOL_VOLUME_DESCRIPTOR");

    const base = addressOf(header).add(headerType.size);

    for (let index = 0; index < header.NumberOfVolumeDescriptors; index += 1) {
        yield host.createTypedObject(base.add(index * volumeType.size),
                                     "xbmap",
                                     "_SYMBOL_VOLUME_DESCRIPTOR");
    }
}

function* walkSymbolTables()
{
    const head = globals().SymbolTableList;
    const headAddress = addressOf(head);

    let current = head.Flink.address;

    while (!isNullAddress(current) && current.compareTo(headAddress) != 0) {
        const table = host.createTypedObject(current, "xbmap", "_SYMBOL_TABLE");

        yield table;
        current = table.ListEntry.Flink.address;
    }
}

//
//  The AVL package stores RTL_BALANCED_LINKS immediately before the caller's
//  element, so the element is at node + sizeof(RTL_BALANCED_LINKS).
//

function balancedLinksSize()
{
    try {
        return host.getModuleType("nt", "_RTL_BALANCED_LINKS").size;
    } catch (e) {
        return 0x20;
    }
}

function* walkAvlNode(nodeAddress, elementOffset)
{
    if (isNullAddress(nodeAddress)) {
        return;
    }

    const node = host.createTypedObject(nodeAddress, "nt", "_RTL_BALANCED_LINKS");

    yield* walkAvlNode(node.LeftChild.address, elementOffset);
    yield nodeAddress.add(elementOffset);
    yield* walkAvlNode(node.RightChild.address, elementOffset);
}

function* walkVolumeTable()
{
    const table = globals().VolumeTable;
    const elementOffset = balancedLinksSize();

    for (const address of walkAvlNode(table.BalancedRoot.RightChild.address,
                                      elementOffset)) {

        yield host.createTypedObject(address, "xbmap", "_VOLUME_TABLE_ENTRY");
    }
}

function* walkSourceLinks(entry)
{
    let current = entry.SourceList;

    while (!isNullAddress(current.address)) {
        yield current;
        current = current.SourceLink;
    }
}

//
//  !xbmreg - dump the registered symbol tables, which is what the image
//  actually handed the driver. Use this to confirm the mapping blob in the
//  running image matches the source YAML.
//

function dumpRegistration()
{
    const tableFlags = {
        "INITIALIZED": SYMBOL_TABLE_INITIALIZED,
        "REGISTRY": SYMBOL_TABLE_REGISTRY,
        "FILE": SYMBOL_TABLE_FILE
    };

    log("");

    let count = 0;

    for (const table of walkSymbolTables()) {
        const header = symbolHeader(table);

        log("Symbol table " + hex(addressOf(table)) +
            "  [" + flagsToString(table.Flags, tableFlags) + "]");
        log("  version " + header.MajorVersion + "." + header.MinorVersion +
            "  volumes " + header.NumberOfVolumeDescriptors +
            "  strings " + header.SizeOfStringTable + " bytes");
        log("");

        let index = 0;

        for (const descriptor of walkVolumeDescriptors(table)) {
            log("    [" + index + "] \"" +
                symbolString(table, descriptor.SourceStringOffset) + "\" -> \"" +
                symbolString(table, descriptor.TargetStringOffset) + "\"" +
                "  (" + descriptor.NumberOfFileDescriptors + " file mappings)");

            index += 1;
        }

        log("");
        count += 1;
    }

    if (count == 0) {
        log("No symbol tables are registered.");
        log("");
    }
}

//
//  !xbmvol - dump the volume table and its binding state. An UNBOUND source
//  volume means no filter instance has claimed the entry, so nothing on that
//  volume will be redirected.
//

function dumpVolumes()
{
    const instanceFlags = {
        "TORN_DOWN": XBM_INSTANCE_FLAG_TORN_DOWN,
        "REPARSE_MODE": XBM_INSTANCE_FLAG_REPARSE_MODE,
        "DEFERRED_BIND": XBM_INSTANCE_FLAG_DEFERRED_BIND
    };

    const table = globals().VolumeTable;

    log("");
    log("Volume table at " + hex(addressOf(table)) +
        "  (" + table.NumberGenericTableElements + " entries, depth " +
        table.DepthOfTree + ")");
    log("");

    let count = 0;

    for (const entry of walkVolumeTable()) {
        const contextAddress = entry.Context.address;

        log("  [" + count + "] \"" + readUnicodeString(entry.String) + "\"" +
            "  (" + hex(addressOf(entry)) + ")");

        if (isNullAddress(contextAddress)) {
            log("        bound to : (null)   <-- UNBOUND");
        } else {
            const context = host.createTypedObject(contextAddress,
                                                   "xbmap",
                                                   "_XBM_INSTANCE_CONTEXT");

            log("        bound to : \"" + readUnicodeString(context.VolumeRoot) +
                "\"  [" + flagsToString(context.InstanceFlags, instanceFlags) + "]");
        }

        let sources = 0;

        for (const link of walkSourceLinks(entry)) {
            log("        maps to  : \"" +
                readUnicodeString(link.Target.String) + "\"" +
                "  (" + link.Descriptor.NumberOfFileDescriptors + " file mappings)");

            sources += 1;
        }

        if (sources == 0) {
            log("        maps to  : nothing (target-only volume)");
        }

        count += 1;
        log("");
    }

    if (count == 0) {
        log("  <empty>");
        log("");
    }
}

function initializeScript()
{
    return [
        new host.apiVersionSupport(1, 7),
        new host.functionAlias(dumpRegistration, "xbmreg"),
        new host.functionAlias(dumpVolumes, "xbmvol")
    ];
}
