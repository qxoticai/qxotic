package com.qxotic.format.json;

import static org.junit.jupiter.api.Assertions.*;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class JsonNumberTest {

    @Test
    void testZero() {
        assertEquals(0L, Json.parse("0"));
    }

    @Test
    void testNegativeZero() {
        Object parsed = Json.parse("-0");
        assertEquals(0L, parsed);
    }

    @Test
    void testNegativeZeroWithDecimal() {
        Object parsed = Json.parse("-0.0");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testPositiveInteger() {
        assertEquals(123L, Json.parse("123"));
    }

    @Test
    void testNegativeInteger() {
        assertEquals(-123L, Json.parse("-123"));
    }

    @Test
    void testLeadingZeroRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse("01"));
        assertTrue(e.getMessage().contains("Leading zeros"));
    }

    @Test
    void testMultipleLeadingZerosRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse("001"));
        assertTrue(e.getMessage().contains("Leading zeros"));
    }

    @Test
    void testPlusSignRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse("+1"));
        assertTrue(e.getMessage().contains("Unexpected character"));
    }

    @Test
    void testDecimalPointWithoutDigitsAfterRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse("1."));
        assertTrue(e.getMessage().contains("digit after decimal point"));
    }

    @Test
    void testDecimalPointWithoutDigitsBeforeRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse(".5"));
        assertTrue(e.getMessage().contains("Unexpected"));
    }

    @Test
    void testSimpleDecimal() {
        Object parsed = Json.parse("0.5");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(new BigDecimal("0.5"), parsed);
    }

    @Test
    void testDecimalWithoutLeadingZero() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse(".5"));
        assertTrue(e.getMessage().contains("Unexpected"));
    }

    @Test
    void testExponentPositive() {
        Object parsed = Json.parse("1e10");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testExponentUppercase() {
        Object parsed = Json.parse("1E10");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testExponentNegative() {
        Object parsed = Json.parse("1E-2", Json.ParseOptions.defaults().decimalsAsBigDecimal(true));
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testExponentPositiveSign() {
        Object parsed = Json.parse("1e+2");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testExponentMissingDigitsRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse("1e"));
        assertTrue(e.getMessage().contains("Exponent missing digits"));
    }

    @Test
    void testDecimalWithExponent() {
        Object parsed = Json.parse("123.456e789");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testLargeInteger() {
        Object parsed = Json.parse("9999999999999999999999999999999999999999");
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(new BigInteger("9999999999999999999999999999999999999999"), parsed);
    }

    @Test
    void testMinLongBoundaryAndNegativeOverflowPromoteToBigInteger() {
        assertEquals(Long.MIN_VALUE, Json.parse("-9223372036854775808"));
        assertEquals(new BigInteger("-92233720368547758085"), Json.parse("-92233720368547758085"));
        assertEquals(new BigInteger("-9223372036854775809"), Json.parse("-9223372036854775809"));
        assertEquals(Long.MAX_VALUE, Json.parse("9223372036854775807"));
        assertEquals(new BigInteger("9223372036854775808"), Json.parse("9223372036854775808"));
    }

    @Test
    void testIsValidMatchesParseOnDoubleOverflowAndRejectsNonAsciiHexEscape() {
        Json.ParseOptions doubles = Json.ParseOptions.defaults().decimalsAsBigDecimal(false);
        assertFalse(Json.isValid("1e400", doubles));
        assertThrows(Json.ParseException.class, () -> Json.parse("1e400", doubles));
        // Arabic-Indic digit zero (U+0660) is not an ASCII hex digit per RFC 8259
        assertThrows(Json.ParseException.class, () -> Json.parse("\"\\u\u0660000\""));
    }

    @Test
    void testLargeDecimal() {
        String json = "12345678901234567890.12345678901234567890";
        Object parsed = Json.parse(json);
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testFractionalNumberWithTrailingZeros() {
        Object parsed = Json.parse("1.500");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(new BigDecimal("1.5")));
    }

    @Test
    void testIntegerWithExponent() {
        Object parsed = Json.parse("1000E2");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testSmallFraction() {
        Object parsed = Json.parse("0.000001");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(new BigDecimal("0.000001"), parsed);
    }

    @Test
    void testLargeExponent() {
        Object parsed = Json.parse("1e308");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testNegativeExponent() {
        Object parsed = Json.parse("1e-307");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testZeroWithExponent() {
        Object parsed = Json.parse("0e10");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(new BigDecimal("0e10"), parsed);
    }

    @Test
    void testNegativeLargeInteger() {
        Object parsed = Json.parse("-9999999999999999999999999999999999999999");
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(new BigInteger("-9999999999999999999999999999999999999999"), parsed);
    }

    @Test
    void testNumberInArray() {
        List<Object> expected = new ArrayList<>();
        expected.add(1L);
        expected.add(2L);
        expected.add(3L);
        assertEquals(expected, Json.parse("[1,2,3]"));
    }

    @Test
    void testNumberInObject() {
        List<Object> result = (List<Object>) Json.parse("[1,2,3]");
        assertEquals(3, result.size());
        assertEquals(1L, result.get(0));
        assertEquals(2L, result.get(1));
        assertEquals(3L, result.get(2));
    }

    @Test
    void testMultipleLeadingZerosWithDecimalRejected() {
        Json.ParseException e = assertThrows(Json.ParseException.class, () -> Json.parse("01.5"));
        assertTrue(e.getMessage().contains("Leading zeros"));
    }

    @Test
    void testZeroFollowedByNumber() {
        assertEquals(10L, Json.parse("10"));
    }

    @Test
    void testZeroWithDecimalPoint() {
        Object parsed = Json.parse("0.0");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    @Test
    void testNegativeDecimal() {
        Object parsed = Json.parse("-1.5");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(new BigDecimal("-1.5"), parsed);
    }

    @Test
    void testNegativeExponentValue() {
        Object parsed = Json.parse("-1e10");
        assertInstanceOf(BigDecimal.class, parsed);
    }

    // ===== Extreme value tests =====

    @Test
    void testExtremePositiveExponent() {
        // Very large positive exponents
        Object parsed = Json.parse("1e999");
        assertInstanceOf(BigDecimal.class, parsed);
        BigDecimal bd = (BigDecimal) parsed;
        assertEquals(0, bd.compareTo(new BigDecimal("1E+999")));

        parsed = Json.parse("1.5e500");
        assertInstanceOf(BigDecimal.class, parsed);
        bd = (BigDecimal) parsed;
        assertEquals(0, bd.compareTo(new BigDecimal("1.5E+500")));
    }

    @Test
    void testExtremeNegativeExponent() {
        // Very small numbers with large negative exponents
        Object parsed = Json.parse("1e-999");
        assertInstanceOf(BigDecimal.class, parsed);
        BigDecimal bd = (BigDecimal) parsed;
        assertEquals(0, bd.compareTo(new BigDecimal("1E-999")));

        parsed = Json.parse("1.5e-500");
        assertInstanceOf(BigDecimal.class, parsed);
        bd = (BigDecimal) parsed;
        assertEquals(0, bd.compareTo(new BigDecimal("1.5E-500")));
    }

    @Test
    void testVeryHighPrecisionDecimals() {
        // Numbers with many decimal places
        String highPrecision = "0.123456789012345678901234567890123456789012345678901234567890";
        Object parsed = Json.parse(highPrecision);
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(new BigDecimal(highPrecision), parsed);

        // Many digits after decimal
        String manyDigits = "1." + "0".repeat(100) + "1";
        parsed = Json.parse(manyDigits);
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(new BigDecimal(manyDigits), parsed);
    }

    @Test
    void testScientificNotationEdgeCases() {
        // Zero exponent
        Object parsed = Json.parse("1e0");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(new BigDecimal("1")));

        parsed = Json.parse("1.5e0");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(new BigDecimal("1.5")));

        // Leading zeros in exponent
        parsed = Json.parse("1e01");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(new BigDecimal("1E+1")));

        parsed = Json.parse("1e001");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(new BigDecimal("1E+1")));

        parsed = Json.parse("1.5e-01");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(new BigDecimal("1.5E-1")));
    }

    @Test
    void testNumberAtLongBoundary() {
        // Test numbers around Long.MAX_VALUE and Long.MIN_VALUE

        // Just below Long.MAX_VALUE
        long maxLongMinusOne = Long.MAX_VALUE - 1;
        Object parsed = Json.parse(Long.toString(maxLongMinusOne));
        assertEquals(maxLongMinusOne, parsed);

        // Long.MAX_VALUE itself
        parsed = Json.parse(Long.toString(Long.MAX_VALUE));
        assertEquals(Long.MAX_VALUE, parsed);

        // Just above Long.MAX_VALUE (should be BigInteger)
        BigInteger aboveMax = BigInteger.valueOf(Long.MAX_VALUE).add(BigInteger.ONE);
        parsed = Json.parse(aboveMax.toString());
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(aboveMax, parsed);

        // Just above Long.MIN_VALUE
        long minLongPlusOne = Long.MIN_VALUE + 1;
        parsed = Json.parse(Long.toString(minLongPlusOne));
        assertEquals(minLongPlusOne, parsed);

        // Long.MIN_VALUE itself
        parsed = Json.parse(Long.toString(Long.MIN_VALUE));
        assertEquals(Long.MIN_VALUE, parsed);

        // Just below Long.MIN_VALUE (should be BigInteger)
        BigInteger belowMin = BigInteger.valueOf(Long.MIN_VALUE).subtract(BigInteger.ONE);
        parsed = Json.parse(belowMin.toString());
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(belowMin, parsed);
    }

    @Test
    void testVeryLargeBigIntegers() {
        // Extremely large integers (hundreds of digits)
        StringBuilder hugeNumber = new StringBuilder();
        hugeNumber.append("9".repeat(100));

        String hugeStr = hugeNumber.toString();
        Object parsed = Json.parse(hugeStr);
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(new BigInteger(hugeStr), parsed);

        // Negative version
        parsed = Json.parse("-" + hugeStr);
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(new BigInteger("-" + hugeStr), parsed);

        // Mixed digits
        hugeNumber = new StringBuilder();
        hugeNumber.append("1234567890".repeat(50));
        hugeStr = hugeNumber.toString();
        parsed = Json.parse(hugeStr);
        assertInstanceOf(BigInteger.class, parsed);
        assertEquals(new BigInteger(hugeStr), parsed);
    }

    @Test
    void testNumbersWithExponentAndHighPrecision() {
        // Complex numbers with both exponent and high precision
        String complex = "12345678901234567890.12345678901234567890e100";
        Object parsed = Json.parse(complex);
        assertInstanceOf(BigDecimal.class, parsed);

        // Verify it parses to correct value
        BigDecimal expected =
                new BigDecimal("12345678901234567890.12345678901234567890").scaleByPowerOfTen(100);
        BigDecimal actual = (BigDecimal) parsed;

        // Compare with tolerance for scale differences
        assertEquals(0, expected.compareTo(actual));
    }

    @Test
    void testZeroVariations() {
        // Many ways to write zero
        assertEquals(0L, Json.parse("0"));

        Object parsed = Json.parse("0.0");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));

        parsed = Json.parse("0e0");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));

        parsed = Json.parse("0e10");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));

        parsed = Json.parse("0e-10");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));

        parsed = Json.parse("0.000");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));
    }

    @Test
    void testNegativeZeroEdgeCases() {
        // Negative zero as integer parses to 0L (no negative zero for integers)
        Object parsed = Json.parse("-0");
        assertEquals(0L, parsed);

        // Decimal forms still parse as BigDecimal
        parsed = Json.parse("-0.0");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));

        parsed = Json.parse("-0e0");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));

        parsed = Json.parse("-0e10");
        assertInstanceOf(BigDecimal.class, parsed);
        assertEquals(0, ((BigDecimal) parsed).compareTo(BigDecimal.ZERO));
    }

    @Test
    void testExponentWithManyDigits() {
        // Exponents with many digits
        Object parsed = Json.parse("1e1234");
        assertInstanceOf(BigDecimal.class, parsed);

        parsed = Json.parse("1e-1234");
        assertInstanceOf(BigDecimal.class, parsed);

        // Very large exponent value (but not too large)
        String hugeExp = "1e" + "9".repeat(5); // 1e99999
        parsed = Json.parse(hugeExp);
        assertInstanceOf(BigDecimal.class, parsed);
    }

    /** A decimal past double's range is refused at its first digit, never read as Infinity. */
    @Test
    void aDecimalPastDoubleRangeIsRefused() {
        Json.ParseOptions doubles = Json.ParseOptions.defaults().decimalsAsBigDecimal(false);
        Json.ParseException e =
                assertThrows(Json.ParseException.class, () -> Json.parse("[1, -1e400]", doubles));
        assertTrue(e.getMessage().contains("Number out of double range"), e.getMessage());
        assertEquals(4, e.getPosition());
        assertEquals(0.0, Json.parse("1e-400", doubles), "underflow is zero, not an error");
        assertEquals(0, new BigDecimal("1E+400").compareTo((BigDecimal) Json.parse("1e400")));
    }
}
