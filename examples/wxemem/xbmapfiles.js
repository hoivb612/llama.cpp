//
//  xbmapfiles.js - dump the per-file mappings of every registered xbmap
//  symbol table and evaluate each one against the gates that
//  XbmRedirectCreate applies in REPARSE_MODE.
//
//  Standalone: does not require xbmap.js to be loaded. It only needs private
//  symbols for xbmap.sys in a kernel debugger session.
//
//      .scriptload c:\temp\xbmapfiles.js
//      !xbmfiles
//
//  Every gate below is a 'continue' in the driver, so a mapping that fails
//  one is silently ignored - there is no error anywhere to find.
//

const SYMBOL_OFFSET_UNUSED = 0xFFFFFFFF;

//
//  Mirrored from maptbl.h.
//

const SYMBOL_FILE_ATTRIBUTES_DIRECTORY  = 0x00000001;
const SYMBOL_FILE_ATTRIBUTES_ANCHORLESS = 0x00000002;

function log(text)
{
    host.diagnostics.debugLog(text + "\n");
}

function isNullAddress(address)
{
    return address === undefined || address.compareTo(0) == 0;
}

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

//
//  XbpGetBaseFileDescriptor offsets the file descriptor array from the
//  symbol table HEADER, not from the volume descriptor.
//

function* walkFileDescriptors(symbolTable, volume)
{
    const header = symbolHeader(symbolTable);
    const fileType = host.getModuleType("xbmap", "_SYMBOL_FILE_DESCRIPTOR");

    const base = addressOf(header).add(volume.FileDescriptorOffset);

    for (let index = 0; index < volume.NumberOfFileDescriptors; index += 1) {
        yield host.createTypedObject(base.add(index * fileType.size),
                                     "xbmap",
                                     "_SYMBOL_FILE_DESCRIPTOR");
    }
}

//
//  Reduce a mapping source the way XbmRedirectCreate does: strip the leading
//  separators, then require that nothing deeper remains.
//

function bareName(source)
{
    let name = source;

    while (name.length > 0 && name[0] == "\\") {
        name = name.substring(1);
    }

    return name;
}

//
//  Apply the gates from XbmRedirectCreate in source order. A mapping that
//  clears all of them resolves from ANY directory on the source volume,
//  which is what a title launched from a subdirectory depends on.
//

function evaluate(descriptor, source)
{
    const reasons = [];
    const attributes = descriptor.Attributes;

    if (!(attributes & SYMBOL_FILE_ATTRIBUTES_ANCHORLESS)) {
        reasons.push("not anchorless");
    }

    if (attributes & SYMBOL_FILE_ATTRIBUTES_DIRECTORY) {
        reasons.push("directory mapping");
    }

    if (descriptor.VersionType != 0) {
        reasons.push("version gated");
    }

    const name = bareName(source);

    if (name.length == 0) {
        reasons.push("source is empty");

    } else if (name.indexOf("\\") >= 0) {
        reasons.push("source is not a bare filename");
    }

    return reasons;
}

function dumpFiles()
{
    log("");

    let tables = 0;
    let total = 0;
    let usable = 0;

    for (const table of walkSymbolTables()) {
        log("Symbol table " + hex(addressOf(table)));

        let volumeIndex = 0;

        for (const volume of walkVolumeDescriptors(table)) {
            const volumeSource = symbolString(table, volume.SourceStringOffset);
            const volumeTarget = symbolString(table, volume.TargetStringOffset);

            log("");
            log("  [" + volumeIndex + "] \"" + volumeSource + "\" -> \"" +
                volumeTarget + "\"  (" + volume.NumberOfFileDescriptors +
                " file mappings)");
            log("");

            let fileIndex = 0;

            for (const descriptor of walkFileDescriptors(table, volume)) {
                const source = symbolString(table, descriptor.SourceStringOffset);
                const target = symbolString(table, descriptor.TargetStringOffset);
                const reasons = evaluate(descriptor, source);

                total += 1;

                let verdict;

                if (reasons.length == 0) {
                    verdict = "ok  any-dir";
                    usable += 1;

                } else {
                    verdict = "SKIPPED (" + reasons.join(", ") + ")";
                }

                log("      [" + fileIndex + "] \"" + source + "\" -> \"" +
                    target + "\"");
                log("           attr 0x" + descriptor.Attributes.toString(16) +
                    "  vertype " + descriptor.VersionType +
                    "  " + verdict);

                fileIndex += 1;
            }

            volumeIndex += 1;
        }

        log("");
        tables += 1;
    }

    if (tables == 0) {
        log("No symbol tables are registered.");
        log("");
        return;
    }

    log("  " + usable + " of " + total +
        " file mappings resolve from any directory.");
    log("");
}

function initializeScript()
{
    return [
        new host.apiVersionSupport(1, 7),
        new host.functionAlias(dumpFiles, "xbmfiles")
    ];
}
