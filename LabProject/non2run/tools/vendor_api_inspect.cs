// Read public metadata only. No vendor instances, file conversion or acquisition.
using System;
using System.IO;
using System.Reflection;
class VendorApiInspect {
    static string folder;
    static int Main(string[] args) {
        folder = args[0];
        AppDomain.CurrentDomain.AssemblyResolve += (s,e) => {
            string path = Path.Combine(folder, new AssemblyName(e.Name).Name+".dll");
            return File.Exists(path) ? Assembly.LoadFrom(path) : null;
        };
        try {
            foreach (string name in new [] {"Delsys.FileReader.dll", "Delsys.FileUtility.dll"}) {
                Assembly a = Assembly.LoadFrom(Path.Combine(folder, name));
                foreach (Type t in a.GetExportedTypes()) {
                    if (!(t.FullName.Contains("Hpf") || t.FullName.Contains("Csv") || t.Name.Contains("Writer") || t.Name.Contains("Reader"))) continue;
                    Console.WriteLine("TYPE "+t.FullName);
                    foreach (ConstructorInfo c in t.GetConstructors()) Console.WriteLine("  CTOR "+c);
                    foreach (MethodInfo m in t.GetMethods(BindingFlags.Public|BindingFlags.Instance|BindingFlags.Static|BindingFlags.DeclaredOnly)) Console.WriteLine("  "+m);
                }
            }
            return 0;
        } catch(Exception e) { Console.WriteLine(e.ToString()); return 1; }
    }
}
