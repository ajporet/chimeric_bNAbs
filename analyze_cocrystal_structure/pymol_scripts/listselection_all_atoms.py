from pymol import cmd, stored

def listselection_all_atoms(selection, output="N", HOH="Y", file_name = "listselection_output.txt"):
    """	
    usage: listselection selection, [output=N/S/P, [HOH=Y/N ]]

    More information at: PymolWiki: http://http://pymolwiki.org/index.php/ListSelection2
    AUTHOR: Pietro Gatti-Lafranconi, 2013
    Modified by Alex Poret, 2026
    CC BY-NC-SA
    """
    printedselection = ""
    extra = ""
    counter = 0  # count CA atoms
    sel = selection
    objs = cmd.get_object_list(sel)

    if HOH == "N":
        sel = selection + " and not resn HOH"
        extra = ", without HOH"

    for obj in objs:
        m1 = cmd.get_model(sel + " and " + obj)

        last_resi = None
        last_chain = None

        for atom in m1.atom:
            # If you actually want to count *residues*, you can use this:
            if (atom.resi != last_resi) or (atom.chain != last_chain):
                last_resi = atom.resi
                last_chain = atom.chain
                # (optionally increment a residue counter here)

            # Collect ALL atoms
            b = atom.b  # B-factor
            x, y, z = atom.coord  # (x, y, z) tuple
            b = atom.b  # B-factor
            printedselection += "%s/%s/%s/%s/%s/%8.3f/%8.3f/%8.3f/%8.3f/%6.2f\n" % (
                obj, atom.chain, atom.name, atom.resn, atom.resi,
                atom.id, x, y, z, b
            )


            #x, y, z = atom.coord  # (x, y, z) tuple
            #printedselection += "%s/%s/%s/%s/%s/%8.3f/%8.3f/%8.3f/%8.3f\n" % (
            #    obj, atom.chain,atom.name, atom.resn, atom.resi, atom.id, x, y, z
            #)
            printedselection += "%s/%s/%s/%s/%s/%8.3f/%8.3f/%8.3f/%8.3f/%6.2f\n" % (
                obj, atom.chain, atom.name, atom.resn, atom.resi,
                atom.id, x, y, z, b
            )
            
            counter += 1

    print("Atoms in '%s%s': %s" % (selection, extra, counter))

    if output == "S":
        print(printedselection)

    if output == "P":
        fname = file_name
        with open(fname, "w") as f:
            f.write("Cα atoms in '%s%s': %s\n" % (selection, extra, counter))
            f.write(printedselection)
        print("Results saved in %s" % fname)

cmd.extend("listselection_all_atoms", listselection_all_atoms)