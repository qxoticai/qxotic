package com.qxotic.jota.runtime.xla;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class XlaClientOptionsTest {

    @Test
    void emptySpecMeansNoOptions() {
        assertTrue(XlaClientOptions.parse(null).isEmpty());
        assertTrue(XlaClientOptions.parse("  ").isEmpty());
        assertTrue(XlaClientOptions.parse(" ; ;").isEmpty());
    }

    @Test
    void knownNamesHaveThePluginsTypes() {
        Map<String, Object> o =
                XlaClientOptions.parse(
                        "preallocate=false; memory_fraction=0.5;visible_devices=0;"
                                + "allocator=platform;cpu_device_count=2;collective_memory_size=0");
        assertEquals(
                List.of(
                        "preallocate",
                        "memory_fraction",
                        "visible_devices",
                        "allocator",
                        "cpu_device_count",
                        "collective_memory_size"),
                List.copyOf(o.keySet()),
                "in order");
        assertEquals(false, o.get("preallocate"));
        assertEquals(0.5f, o.get("memory_fraction"));
        assertArrayEquals(new long[] {0}, (long[]) o.get("visible_devices"), "a one-element list");
        assertEquals("platform", o.get("allocator"));
        assertEquals(2L, o.get("cpu_device_count"));
        assertEquals(0L, o.get("collective_memory_size"));
    }

    @Test
    void unknownNamesAreInferred() {
        Map<String, Object> o =
                XlaClientOptions.parse("a=true;b=-3;c=1, 2,3;d=0.25;e=1e-3;f=hello world;g=");
        assertEquals(true, o.get("a"));
        assertEquals(-3L, o.get("b"));
        assertArrayEquals(new long[] {1, 2, 3}, (long[]) o.get("c"));
        assertEquals(0.25f, o.get("d"));
        assertEquals(1e-3f, o.get("e"));
        assertEquals("hello world", o.get("f"));
        assertEquals("", o.get("g"));
    }

    @Test
    void explicitTypesWin() {
        Map<String, Object> o =
                XlaClientOptions.parse("x:string=42;y:int64list=7;z:float=1;w:INT64=5");
        assertEquals("42", o.get("x"));
        assertArrayEquals(new long[] {7}, (long[]) o.get("y"));
        assertEquals(1f, o.get("z"));
        assertEquals(5L, o.get("w"));
    }

    @Test
    void badEntriesNameTheOption() {
        var e = assertThrows(IllegalArgumentException.class, () -> XlaClientOptions.parse("oops"));
        assertTrue(e.getMessage().contains("name=value"), e.getMessage());
        e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> XlaClientOptions.parse("preallocate=yes"));
        assertTrue(e.getMessage().contains("preallocate=yes"), e.getMessage());
        e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> XlaClientOptions.parse("cpu_device_count=two"));
        assertTrue(e.getMessage().contains("cpu_device_count"), e.getMessage());
        e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> XlaClientOptions.parse("cpu_device_count:string=2"));
        assertTrue(e.getMessage().contains("int64"), e.getMessage());
        assertEquals(
                2L, XlaClientOptions.parse("cpu_device_count:int64=2").get("cpu_device_count"));
        e = assertThrows(IllegalArgumentException.class, () -> XlaClientOptions.parse("x:map=1"));
        assertTrue(e.getMessage().contains("unknown type"), e.getMessage());
    }

    @Test
    void describeShowsLists() {
        assertEquals(
                "visible_devices=[0, 1];preallocate=false",
                XlaClientOptions.describe(
                        XlaClientOptions.parse("visible_devices=0,1;preallocate=false")));
    }
}
